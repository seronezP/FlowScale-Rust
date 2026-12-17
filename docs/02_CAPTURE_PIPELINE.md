# 02 — Zero-Copy Window Capture (`ScreenCaptureKit`)

This document describes the ScreenCaptureKit capture pipeline: shareable window
enumeration and filtering, `SCStream` configuration, the Objective-C
`CaptureDelegate`, zero-copy `IOSurface` → `MTLTexture` mapping, sRGB color
enforcement, duplicate-frame rejection, async resize protection, the bounded
ring buffer, and target window selection.

Source files:

- `src/capture/mod.rs`
- `src/capture/stream.rs`
- `src/capture/window_picker.rs`

---

## 1. Pipeline Overview

```text
SCShareableContent::getShareableContentWithCompletionHandler  (async, 5 s timeout)
        │  windows()
        ▼
ScreenCapture::list_windows()  ── filters: 300x300 min, system/UI app names
        │
        ├── window_picker::find_window_by_pid(pid)   (frontmost app, largest area)
        └── window_picker::select_target_window(filter) (CLI fallback)
        │
        ▼
ScreenCapture::start(device, SCWindow, pixel_w, pixel_h, 60)
        │  capture_dimensions()  ── 2200 px wide cap, even rounding
        │  SCContentFilter::initWithDesktopIndependentWindow
        │  make_stream_config(): BGRA, queueDepth 2, scalesToFit YES,
        │                         kCGColorSpaceSRGB, minFrameInterval 1/60
        │  CaptureDelegate (define_class! SCStreamOutput)
        │  SCStream::addStreamOutput_type_sampleHandlerQueue_error
        │  startCaptureWithCompletionHandler (5 s timeout)
        ▼
CaptureDelegate::stream_didOutputSampleBuffer_ofType (ScreenCaptureKit queue)
        │  skip Idle status (1)
        │  CMSampleBuffer -> image_buffer -> CVPixelBufferGetIOSurface -> CFRetain
        │  reject wrong expected_size (async updateConfiguration lag)
        │  duplicate filter (< 45 ms): DirtyRects empty OR 64-pt FNV-1a match
        │  MTLTextureDescriptor BGRA8Unorm / ShaderRead
        │  device.newTextureWithDescriptor_iosurface_plane(plane 0)  [zero-copy]
        │  delivered.fetch_add(1)
        │  ring.push_back (evict oldest at capacity 3)
        ▼
ScreenCapture::pop_next_frame()  ◄── main loop (FIFO, bounded ring of 3)
```

---

## 2. `WindowInfo`

```rust
#[derive(Debug, Clone)]
pub struct WindowInfo {
    pub window_id: u32,   // CGWindowID
    pub owner_pid: i32,
    pub title: String,
    pub app_name: String,
    pub x: f64,           // ScreenCaptureKit / top-left logical coords
    pub y: f64,
    pub width: u32,
    pub height: u32,
}
```

Logical dimensions/position come from `SCWindow::frame()` (points, top-left
origin). The actual live bounds used at runtime come from
`ScreenCapture::target_bounds()` — which prefers WindowServer
`CGWindowListCopyWindowInfo` over the potentially stale `SCWindow::frame()`.

---

## 3. `ScreenCapture::list_windows()`

1. Calls `SCShareableContent::getShareableContentWithCompletionHandler` with an
   `RcBlock` that sends the retained `SCShareableContent` (or an error string)
   through an `mpsc` channel.
2. Waits up to **5 seconds** (`rx.recv_timeout(Duration::from_secs(5))`). A
   timeout maps to:
   `"Timeout waiting for Screen Recording permission / SCShareableContent"`.
3. Iterates `content.windows()` and drops windows with:
   - `width < 300 || height < 300` (logical points),
   - `app_name` in `"Dock"`, `"Window Server"`, `"Control Center"`,
     `"SystemUIServer"`, `"Notification Center"`, `"Обои"`, `"Wallpaper"`.
4. Empty titles are **never** filtered here: borderless fullscreen games
   (Minecraft / LWJGL / SDL) often expose no title and cover the display.
5. Returns `Vec<(Retained<SCWindow>, WindowInfo)>`.

> Note the two-stage filtering: `list_windows()` applies a 300×300 minimum,
> while `window_picker::is_suitable()` applies 300×200 plus its own
> `EXCLUDED_APPS` list. Because `list_windows()` runs first, windows smaller
> than 300 px in either dimension never reach the picker.

---

## 4. Target Selection (`src/capture/window_picker.rs`)

Constants:

```rust
const EXCLUDED_APPS: &[&str] = &[
    "flowscale-macos", "Finder", "Zed", "Terminal", "Spotlight",
    "Dock", "Window Server", "Центр уведомлений", "Control Center",
];
const MIN_WIDTH: u32 = 300;
const MIN_HEIGHT: u32 = 200;
```

- `is_suitable(info)`: not in `EXCLUDED_APPS`, `width >= 300`, `height >= 200`.
  Deliberately does **not** reject empty titles or display-sized bounds so
  fullscreen games stay selectable.
- `print_windows(&windows)`: prints the diagnostic table
  `=== Available Windows ===` with `[i] ID=... | App — 'Title' (WxH at x,y)`.
- `find_window_by_pid(target_pid)`:
  - Returns `Err("No frontmost application PID available")` for PID 0.
  - Calls `list_windows()`, prints table, filters `owner_pid == target_pid &&
    is_suitable`, returns the **largest window by area** (`width * height`),
    or an error.
- `select_target_window(filter_arg: Option<&str>)`:
  - Prints table.
  - For each suitable window: if a filter is present, matches
    case-insensitively whether `app_name` or `title` **contains** the filter, or
    whether `window_id.to_string() == filter` (exact). Without a filter returns
    the first suitable window.
  - Used only as the fallback when the frontmost PID lookup fails (see
    `01_APP_AND_MAIN_LOOP.md`).

---

## 5. Capture Surface Dimensions

```rust
pub(crate) fn capture_dimensions(pixel_width: u32, pixel_height: u32) -> (u32, u32) {
    let mut capture_w = pixel_width.max(2);
    let mut capture_h = pixel_height.max(2);
    if capture_w > 2200 {
        let scale = 2200.0 / capture_w as f64;
        capture_w = 2200;
        capture_h = ((capture_h as f64 * scale).round() as u32).max(2);
    }
    ((capture_w & !1).max(2), (capture_h & !1).max(2))
}
```

- Caps the capture surface at **2200 px wide** (≈1440p 16:9 on Retina) while
  preserving aspect ratio; the presenter upscales back to the display.
- Minimum 2 px per axis.
- Rounds both dimensions down to even values (`& !1`). Even dimensions matter
  for:
  - VideoToolbox NV12 4:2:0 chroma planes (`w/2 × h/2`),
  - parity guarantees in the neural engine's 16-px-aligned array grid,
  - MetalFX spatial scaler requirements.
- `ScreenCapture::start` returns the capped dimensions via
  `capture_size()`; `main` sizes `FrameGen` from those, not from uncapped
  Retina pixels.

---

## 6. `SCStreamConfiguration` (`make_stream_config`)

```rust
fn make_stream_config(capture_w: u32, capture_h: u32, target_fps: u32)
    -> Retained<SCStreamConfiguration>
```

| Property | Value | Reason |
|---|---|---|
| `width`, `height` | `capture_w`, `capture_h` | Capped, even capture surface. |
| `pixelFormat` | `0x42475241` (`kCVPixelFormatType_32BGRA` / `'BGRA'`) | Matches `MTLPixelFormat::BGRA8Unorm`. |
| `queueDepth` | `2` | Minimal internal SCStream queue. |
| `showsCursor` | `false` | No cursor in the overlay output. |
| `scalesToFit` | `YES` (sent with `msg_send![config, setScalesToFit:]`) | Always fill the entire IOSurface so ScreenCaptureKit never letterboxes/pillarboxes black margin bars. |
| `colorSpaceName` | `kCGColorSpaceSRGB` (if non-null) | Explicit sRGB output so Display P3 panel values are converted at the capture source instead of presented as sRGB (washed-out grays). |
| `minimumFrameInterval` | `CMTime { value: 1, timescale: max(target_fps,1), flags: Valid, epoch: 0 }` | Requests up to `target_fps` (60) source cadence. |

The CoreGraphics symbol is declared directly via FFI to avoid adding
`objc2-core-graphics` to the dependency graph:

```rust
#[link(name = "CoreGraphics", kind = "framework")]
extern "C" { static kCGColorSpaceSRGB: *const c_void; }
```

---

## 7. `CaptureDelegate` (Objective-C class via `define_class!`)

```rust
struct DelegateIvars {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    frames: Arc<Mutex<VecDeque<CapturedFrame>>>,
    delivered: Arc<AtomicU64>,
    expected_size: Arc<Mutex<(u32, u32)>>,
    last_frame_hash: Mutex<u64>,
    last_accepted_ts: Mutex<f64>,
    start_time: Instant,
}
```

The class is declared:

```rust
define_class!(
    #[unsafe(super(NSObject))]
    #[thread_kind = AnyThread]
    #[ivars = DelegateIvars]
    struct CaptureDelegate;

    unsafe impl NSObjectProtocol for CaptureDelegate {}

    unsafe impl SCStreamOutput for CaptureDelegate {
        #[unsafe(method(stream:didOutputSampleBuffer:ofType:))]
        unsafe fn stream_didOutputSampleBuffer_ofType(...) { ... }
    }
);
```

- `#[thread_kind = AnyThread]`: ScreenCaptureKit may invoke the delegate from an
  arbitrary internal queue (no sample handler queue was given to
  `addStreamOutput_type_sampleHandlerQueue_error(..., None)`), so all shared
  state is synchronized with `Mutex` / atomics.
- Only `SCStreamOutputType::Screen` outputs are processed.
- `CaptureDelegate::new(...)` allocates, sets ivars, and calls `[super init]`.
- The retained delegate is stored as `_delegate` in `ScreenCapture` to keep the
  Objective-C object alive for the stream lifetime.

### 7.1 Frame status filtering

```rust
unsafe fn sample_frame_status(sample_buffer: &CMSampleBuffer) -> Option<i32>
```

Reads the first sample attachment dictionary via
`CMSampleBufferGetSampleAttachmentsArray`, looks up
`SCStreamFrameInfoStatus` with `CFDictionaryGetValue`, and extracts a signed
32-bit integer with `CFNumberGetValue(..., kCFNumberSInt32Type = 3, ...)`.

| Status | Meaning | Handling |
|---|---|---|
| `0` | Complete | Accepted |
| `1` | Idle (window did not redraw) | **Skipped** (`return`) |
| `2` | Started | Accepted |
| missing / unreadable | Unknown | Accepted |

Only Idle frames are dropped. Complete, Started and missing-status frames are
accepted so startup never stalls and capped 30/40 FPS sources deliver exact,
jitter-free frames.

### 7.2 Zero-copy IOSurface → Metal texture

```text
sample_buffer.image_buffer()            -> &CVImageBuffer (CVPixelBuffer)
CVPixelBufferGetIOSurface(&image_buf)   -> *mut IOSurfaceRef (raw pointer, +1 retained)
CFRetain(raw_surface)                   -> safe across descriptor creation
io_surface.width() / height()           -> validate > 0, match expected_size
MTLTextureDescriptor BGRA8Unorm, mipmapped: false, usage ShaderRead
device.newTextureWithDescriptor_iosurface_plane(&desc, io_surface, 0)
CFRelease(raw_surface)
```

- `CVPixelBufferGetIOSurface`, `CFRetain`, `CFRelease`,
  `CMSampleBufferGetSampleAttachmentsArray`, `CFArrayGetCount`,
  `CFArrayGetValueAtIndex`, `CFDictionaryGetValue`, `CFNumberGetValue` are
  declared in a local `extern "C"` block (no extra crate needed).
- The texture wraps the same `IOSurface` backing store; there is **no CPU pixel
  copy**. The texture usage is `ShaderRead` only.
- `newTextureWithDescriptor_iosurface_plane` is called with plane `0`.
- On any null/zero failure, the retained `IOSurface` is released and the frame
  is dropped.

### 7.3 Duplicate compositor frame filtering

In windowed mode WindowServer can composite duplicate window updates at 60 Hz
even when the game renders at 30 FPS. The delegate rejects such frames using
two signals **only within a 45 ms window** (`DUPLICATE_SKIP_WINDOW_SECS =
0.045`) after the last accepted frame:

1. **`SCStreamFrameInfoDirtyRects` empty** —
   `sample_dirty_rects_empty(sample_buffer)` returns `true` when the frame
   attachments carry a `DirtyRects` array and `CFArrayGetCount(value) == 0`
   (WindowServer composited a duplicate window update).
2. **FNV-1a pixel fingerprint** —
   `sample_surface_hash(raw_surface, w, h)`:
   - Locks the surface read-only:
     `IOSurfaceLock(surface, IOSURFACE_LOCK_READ_ONLY = 0x1, null)`.
   - Reads `IOSurfaceGetBaseAddress` and `IOSurfaceGetBytesPerRow`; requires
     `stride >= w * 4`.
   - Samples an **8×8 grid of 64 evenly spaced BGRA pixels**:
     `px = gx * (w - 1) / 7`, `py = gy * (h - 1) / 7`, unaligned `u32` read,
     bytes hashed in little-endian order with 64-bit FNV-1a:
     - offset basis `0xcbf2_9ce4_8422_2325`
     - prime `0x0000_0100_0000_01b3`
   - Unlocks the surface and returns `Some(hash)` (or `None` if no pixels).

Decision logic:

```rust
let within_dup_window = now - last_accepted < 0.045;
let surface_hash = sample_surface_hash(raw_surface, w, h);

if within_dup_window {
    let dirty_empty = sample_dirty_rects_empty(sample_buffer);
    let same_pixels  = surface_hash.is_some_and(|h| h == last_frame_hash);
    if dirty_empty || same_pixels {
        // CFRelease and drop
    }
}
```

- Outside the 45 ms window duplicates are accepted so static pause menus still
  refresh at a low rate (comment: "while still letting static pause menus
  refresh at ~22 FPS").
- Because the check is gated on the time window, the hash is only computed (and
  `IOSurfaceLock` only taken) when `within_dup_window` ... note the code
  computes `surface_hash` unconditionally before the `if within_dup_window`
  block, then uses it after acceptance to update `last_frame_hash`.
- On acceptance, `last_frame_hash` and `last_accepted_ts` are updated.

### 7.4 Async resize protection (`expected_size`)

`SCStream::updateConfiguration_completionHandler` is asynchronous; one to three
frames delivered after a resize request can still carry the old surface
dimensions. The delegate checks:

```rust
if (w as u32, h as u32) != *self.ivars().expected_size.lock()? {
    CFRelease(raw_surface);
    return;
}
```

- `expected_size` is an `Arc<Mutex<(u32, u32)>>` shared between `ScreenCapture`
  and the delegate.
- Written by `ScreenCapture::update_size` immediately after the async
  `updateConfiguration` call; stale-dimension frames are dropped before
  hashing/texture creation.
- On resize, `ScreenCapture::update_size` also clears the frame ring and resets
  `last_frame_hash = 0` so the first post-resize frame is never skipped as a
  duplicate.

### 7.5 Ring buffer

```rust
const CAPTURE_QUEUE_CAPACITY: usize = 3;
```

- `CapturedFrame { texture: Retained<ProtocolObject<dyn MTLTexture>>, timestamp: f64 }`
  where `timestamp` is seconds since `CaptureDelegate::start_time` (steady
  `Instant`).
- On accepted frame: `delivered.fetch_add(1, Relaxed)`, then lock the
  `VecDeque`: if `len >= 3` pop_front (oldest) and `push_back(new_frame)`.
- `delivered` counts **unique accepted frames before ring eviction**, so the HUD
  source FPS (`Telemetry::sync_source_frames`) reflects the true SCStream rate
  even if the consumer is momentarily behind. `queue_len()` (0..=3) and
  `pop_next_frame()` operate on the ring itself.

---

## 8. `ScreenCapture` API

```rust
pub struct ScreenCapture {
    stream: Retained<SCStream>,
    target_window: Retained<SCWindow>,
    _delegate: Retained<CaptureDelegate>,
    frames: Arc<Mutex<VecDeque<CapturedFrame>>>,
    delivered: Arc<AtomicU64>,
    expected_size: Arc<Mutex<(u32, u32)>>,
    window_id: u32,
    owner_pid: i32,
    last_capture_size: (u32, u32),
}
```

| Method | Description |
|---|---|
| `list_windows() -> Result<Vec<(SCWindow, WindowInfo)>, String>` | Enumerates shareable windows (async 5 s timeout). |
| `start(device, window, pixel_width, pixel_height, target_fps) -> Result<Self, String>` | Applies cap, creates `SCContentFilter` (desktop-independent window), config, delegate, `SCStream`, adds Screen output, starts capture with 5 s completion timeout. |
| `pop_next_frame() -> Option<CapturedFrame>` | Pops oldest frame FIFO. |
| `queue_len() -> usize` | Current ring depth (0..=3). |
| `delivered_frames() -> u64` | Monotonic count of accepted unique frames. |
| `window_id() -> u32` | Target CGWindowID. |
| `owner_pid() -> i32` | Target owning PID. |
| `capture_size() -> (u32, u32)` | Last post-cap `SCStreamConfiguration` dimensions. |
| `update_size(pixel_width, pixel_height, target_fps)` | Reconfigures the stream when either capped dimension changes by ≥ 2 px. |
| `target_bounds() -> (f64, f64, f64, f64)` | Live logical bounds (x, y, w, h), top-left origin. |

### 8.1 `start()`

- `SCContentFilter::initWithDesktopIndependentWindow(SCContentFilter::alloc(), &window)`
  — captures only the target window content, desktop-independent.
- `SCStream::initWithFilter_configuration_delegate(alloc(), &filter, &config, None)`
  — no stream delegate; output is delivered through the `SCStreamOutput`
  protocol object.
- `addStreamOutput_type_sampleHandlerQueue_error(proto_delegate, Screen, None)`
  — `None` queue means ScreenCaptureKit delivers on its own internal queue.
- `startCaptureWithCompletionHandler` waits on the channel with a 5 s timeout;
  errors map to `"SCStream start error: ..."`.

### 8.2 `update_size()`

```rust
pub fn update_size(&mut self, pixel_width: u32, pixel_height: u32, target_fps: u32) {
    let (new_w, new_h) = capture_dimensions(pixel_width, pixel_height);
    let (old_w, old_h) = self.last_capture_size;
    if new_w.abs_diff(old_w) < 2 && new_h.abs_diff(old_h) < 2 { return; }
    let new_config = make_stream_config(new_w, new_h, target_fps);
    self.stream.updateConfiguration_completionHandler(&new_config, None);
    self.last_capture_size = (new_w, new_h);
    *self.expected_size.lock() = (new_w, new_h);
    self.frames.lock().clear();
    *self._delegate.ivars().last_frame_hash.lock() = 0;
    println!("[Capture] stream resized -> {}x{} px", new_w, new_h);
}
```

- Threshold: both capped dimensions must differ by less than 2 px to skip.
- `expected_size` is updated **before** the async configuration completes, so
  stale old-dimension frames are rejected by the delegate.
- Ring is flushed and duplicate fingerprint reset.
- Logs `[Capture] stream resized -> WxH px`.

### 8.3 `target_bounds()`

```rust
pub fn target_bounds(&self) -> (f64, f64, f64, f64) {
    if let Some(bounds) = crate::overlay::live_window_bounds(self.window_id) {
        return bounds;
    }
    let frame = unsafe { self.target_window.frame() };
    (frame.origin.x, frame.origin.y, frame.size.width, frame.size.height)
}
```

- Prefers `overlay::live_window_bounds` (`CGWindowListCopyWindowInfo` with
  `kCGWindowListOptionIncludingWindow`) because `SCWindow::frame()` is cached
  and stale across fullscreen/windowed transitions.
- Falls back to cached `SCWindow::frame()` when WindowServer query fails.
- Returned coordinates are **top-left origin logical points**, suitable for
  `snap_to_sc_rect` which performs the Cocoa Y-flip.

### 8.4 `Drop`

```rust
impl Drop for ScreenCapture {
    fn drop(&mut self) {
        unsafe { self.stream.stopCaptureWithCompletionHandler(None); }
    }
}
```

Dropping `ScreenCapture` (via `stop_capture()` in `main`) stops the stream; no
completion handler wait is performed. The retained delegate and target window
are released with the struct.

---

## 9. Threading & Synchronization Model

| State | Owner / Location | Sync |
|---|---|---|
| `SCStream` output callback | ScreenCaptureKit internal queue | `define_class!` `AnyThread`; delegate method immutable refs |
| Frame ring `VecDeque<CapturedFrame>` | Shared `Arc<Mutex<...>>` | `Mutex`; push/pop/len/clear |
| `expected_size` | Shared `Arc<Mutex<(u32,u32)>>` | `Mutex` |
| `last_frame_hash`, `last_accepted_ts` | Delegate ivars | `Mutex` |
| `delivered` | Shared `Arc<AtomicU64>` | `Relaxed` atomic |
| `MTLTexture` wrappers | Retained inside `CapturedFrame` | Texture stays valid while retained |

The delegate never blocks on the GPU; creating an IOSurface-backed
`MTLTexture` is cheap and the texture is only read later on the shared
`MTLCommandQueue`.

---

## 10. Edge Cases & Known Limitations

- **Permission failures**: missing Screen Recording permission manifests as a
  5 s timeout on `SCShareableContent` or `SCStream` start, surfaced as an error
  string printed by `main` (capture does not start).
- **System windows**: `list_windows()` filters by app name with localized
  entries (`"Обои"`, `"Wallpaper"`, `"Центр уведомлений"` etc. in picker).
  New system UI process names may appear in the table.
- **Duplicate detector trade-offs**: 64 sampled pixels can produce false
  positives for frames that differ only outside the sampled grid within 45 ms;
  conversely motion exactly on unsampled pixels with empty DirtyRects is still
  dropped by the DirtyRects branch. Static content refreshes at least once per
  45 ms window.
- **Hashing cost**: the 64-pixel FNV hash runs inside `IOSurfaceLock` on the
  capture callback thread for every delivered frame (regardless of the 45 ms
  gate); it is O(64) and lock/unlock only, intended to be cheaper than a GPU
  readback.
- **`SCWindow::frame()` staleness**: mitigated for window bounds by
  `target_bounds()`; initial `WindowInfo` (logical size for first stream start)
  still comes from `SCWindow::frame()`.
- **Capture cap vs Retina**: capture never exceeds 2200 px wide; sharpness
  beyond that relies on MetalFX Spatial / Lanczos-3 upscaling to the Retina
  drawable.
- **`CFRetain`/`CFRelease` balance**: `raw_surface` is retained immediately after
  `CVPixelBufferGetIOSurface` and released on every early return and after
  texture creation.
