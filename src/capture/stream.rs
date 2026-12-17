use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use block2::RcBlock;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::{define_class, msg_send, AnyThread, DefinedClass};
use objc2_core_media::CMSampleBuffer;
use objc2_core_video::CVImageBuffer;
use objc2_foundation::{NSError, NSObject, NSObjectProtocol};
use objc2_io_surface::IOSurfaceRef;
use objc2_metal::{MTLDevice, MTLPixelFormat, MTLTexture, MTLTextureDescriptor, MTLTextureUsage};
use objc2_screen_capture_kit::{
    SCContentFilter, SCShareableContent, SCStream, SCStreamConfiguration, SCStreamFrameInfoDirtyRects,
    SCStreamFrameInfoStatus, SCStreamOutput, SCStreamOutputType, SCWindow,
};

extern "C" {
    fn CVPixelBufferGetIOSurface(pixel_buffer: &CVImageBuffer) -> *mut IOSurfaceRef;
    fn CFRetain(cf: *const c_void) -> *const c_void;
    fn CFRelease(cf: *const c_void);
    fn CMSampleBufferGetSampleAttachmentsArray(
        sample_buffer: *const c_void,
        create_if_necessary: u8,
    ) -> *const c_void;
    fn CFArrayGetCount(the_array: *const c_void) -> isize;
    fn CFArrayGetValueAtIndex(the_array: *const c_void, idx: isize) -> *const c_void;
    fn CFDictionaryGetValue(the_dict: *const c_void, key: *const c_void) -> *const c_void;
    fn CFNumberGetValue(number: *const c_void, the_type: isize, value_ptr: *mut c_void) -> u8;
}

// IOSurface read-only access for the fast duplicate-frame pixel hash. Declared
// here instead of enabling the extra `objc2-io-surface` features we don't need.
#[link(name = "IOSurface", kind = "framework")]
extern "C" {
    fn IOSurfaceLock(buffer: *const c_void, options: u32, seed: *mut u32) -> i32;
    fn IOSurfaceUnlock(buffer: *const c_void, options: u32, seed: *mut u32) -> i32;
    fn IOSurfaceGetBaseAddress(buffer: *const c_void) -> *const u8;
    fn IOSurfaceGetBytesPerRow(buffer: *const c_void) -> usize;
}

const IOSURFACE_LOCK_READ_ONLY: u32 = 0x0000_0001;
const DUPLICATE_SKIP_WINDOW_SECS: f64 = 0.045;
const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

// Minimal CoreGraphics FFI for forcing ScreenCaptureKit's output color space
// to sRGB. Declared here instead of pulling `objc2-core-graphics` into Cargo.toml.
#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {
    static kCGColorSpaceSRGB: *const c_void;
}

/// Caps the capture surface at ~1440p (2200 px wide) on Retina displays and
/// rounds to even dimensions, matching the `SCStreamConfiguration` surface.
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

fn make_stream_config(
    capture_w: u32,
    capture_h: u32,
    target_fps: u32,
) -> Retained<SCStreamConfiguration> {
    let config = unsafe { SCStreamConfiguration::new() };
    unsafe {
        config.setWidth(capture_w as usize);
        config.setHeight(capture_h as usize);
        config.setPixelFormat(0x42475241); // 'BGRA'
        config.setQueueDepth(2);
        config.setShowsCursor(false);
        // Always fill the entire IOSurface with the captured window so
        // ScreenCaptureKit never letterboxes/pillarboxes black margin bars.
        let _: () = msg_send![&*config, setScalesToFit: objc2::runtime::Bool::YES];
        // Explicit sRGB output so Display P3 panel values are converted at the
        // capture source instead of being presented as sRGB (washed-out grays).
        if !kCGColorSpaceSRGB.is_null() {
            let _: () = msg_send![&*config, setColorSpaceName: kCGColorSpaceSRGB];
        }
        let interval = objc2_core_media::CMTime {
            value: 1,
            timescale: target_fps.max(1) as i32,
            flags: objc2_core_media::CMTimeFlags(1),
            epoch: 0,
        };
        config.setMinimumFrameInterval(interval);
    }
    config
}

/// Returns the ScreenCaptureKit frame status from the sample buffer attachments, if present.
/// 0 = Complete, 1 = Idle (window did not redraw), 2 = Started.
unsafe fn sample_frame_status(sample_buffer: &CMSampleBuffer) -> Option<i32> {
    let attachments =
        CMSampleBufferGetSampleAttachmentsArray(sample_buffer as *const _ as *const c_void, 0);
    if attachments.is_null() || CFArrayGetCount(attachments) <= 0 {
        return None;
    }
    let dict = CFArrayGetValueAtIndex(attachments, 0);
    if dict.is_null() {
        return None;
    }
    let key = SCStreamFrameInfoStatus as *const _ as *const c_void;
    let value = CFDictionaryGetValue(dict, key);
    if value.is_null() {
        return None;
    }
    let mut status: i32 = 0;
    // kCFNumberSInt32Type = 3
    if CFNumberGetValue(value, 3, &mut status as *mut i32 as *mut c_void) == 0 {
        return None;
    }
    Some(status)
}

/// Returns `true` when the frame attachments carry a `DirtyRects` array and it
/// is empty (WindowServer composited a duplicate window update).
unsafe fn sample_dirty_rects_empty(sample_buffer: &CMSampleBuffer) -> bool {
    let attachments =
        CMSampleBufferGetSampleAttachmentsArray(sample_buffer as *const _ as *const c_void, 0);
    if attachments.is_null() || CFArrayGetCount(attachments) <= 0 {
        return false;
    }
    let dict = CFArrayGetValueAtIndex(attachments, 0);
    if dict.is_null() {
        return false;
    }
    let key = SCStreamFrameInfoDirtyRects as *const _ as *const c_void;
    let value = CFDictionaryGetValue(dict, key);
    if value.is_null() {
        return false;
    }
    CFArrayGetCount(value) == 0
}

/// Ultra-fast 64-pixel FNV-1a fingerprint of the locked IOSurface. Used to
/// reject duplicate compositor frames (identical pixels within a 45 ms window)
/// without a GPU readback.
unsafe fn sample_surface_hash(raw_surface: *mut IOSurfaceRef, w: usize, h: usize) -> Option<u64> {
    if w == 0 || h == 0 {
        return None;
    }
    if IOSurfaceLock(
        raw_surface as *const c_void,
        IOSURFACE_LOCK_READ_ONLY,
        std::ptr::null_mut(),
    ) != 0
    {
        return None;
    }
    let base = IOSurfaceGetBaseAddress(raw_surface as *const c_void);
    let stride = IOSurfaceGetBytesPerRow(raw_surface as *const c_void);
    let mut hash = FNV_OFFSET_BASIS;
    let has_pixels = !base.is_null() && stride >= w.saturating_mul(4);
    if has_pixels {
        // 8x8 grid of evenly spaced BGRA pixels.
        for i in 0..64usize {
            let gx = i % 8;
            let gy = i / 8;
            let px = gx * (w - 1) / 7;
            let py = gy * (h - 1) / 7;
            let offset = py * stride + px * 4;
            let pixel = (base.add(offset) as *const u32).read_unaligned();
            for byte in pixel.to_le_bytes() {
                hash ^= byte as u64;
                hash = hash.wrapping_mul(FNV_PRIME);
            }
        }
    }
    IOSurfaceUnlock(
        raw_surface as *const c_void,
        IOSURFACE_LOCK_READ_ONLY,
        std::ptr::null_mut(),
    );
    if has_pixels {
        Some(hash)
    } else {
        None
    }
}

pub struct CapturedFrame {
    pub texture: Retained<ProtocolObject<dyn MTLTexture>>,
    pub timestamp: f64,
}

/// Bounded capture queue depth. Three frames keeps latency strictly bounded to
/// 1-2 source frames while leaving enough backlog to absorb uneven frametimes.
const CAPTURE_QUEUE_CAPACITY: usize = 3;

#[derive(Debug, Clone)]
pub struct WindowInfo {
    pub window_id: u32,
    pub owner_pid: i32,
    pub title: String,
    pub app_name: String,
    pub x: f64,
    pub y: f64,
    pub width: u32,
    pub height: u32,
}

struct DelegateIvars {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    frames: Arc<Mutex<VecDeque<CapturedFrame>>>,
    /// Monotonic count of unique frames accepted from `SCStream`. Counted before
    /// the bounded ring can drop a stale frame, so the HUD reports the true source
    /// FPS rather than the rate at which the render loop happened to pop frames.
    delivered: Arc<AtomicU64>,
    /// Expected capture surface dimensions. Frames still carrying the previous
    /// dimensions during an asynchronous `updateConfiguration` transition are
    /// dropped so they never enter the queue with a mismatched size.
    expected_size: Arc<Mutex<(u32, u32)>>,
    /// FNV-1a fingerprint of the last accepted frame's sampled pixels.
    last_frame_hash: Mutex<u64>,
    /// `start_time` elapsed seconds when the last frame was accepted.
    last_accepted_ts: Mutex<f64>,
    start_time: Instant,
}

define_class!(
    #[unsafe(super(NSObject))]
    #[thread_kind = AnyThread]
    #[ivars = DelegateIvars]
    struct CaptureDelegate;

    unsafe impl NSObjectProtocol for CaptureDelegate {}

    unsafe impl SCStreamOutput for CaptureDelegate {
        #[unsafe(method(stream:didOutputSampleBuffer:ofType:))]
        #[allow(non_snake_case)]
        unsafe fn stream_didOutputSampleBuffer_ofType(
            &self,
            _stream: &SCStream,
            sample_buffer: &CMSampleBuffer,
            output_type: SCStreamOutputType,
        ) {
            if output_type != SCStreamOutputType::Screen {
                return;
            }
            // Skip only Idle frames (status == 1, window did not redraw). Complete (0),
            // Started (2), and missing status are always accepted so startup never stalls and
            // capped 30/40 FPS sources deliver exact, jitter-free frames.
            if unsafe { sample_frame_status(sample_buffer) } == Some(1) {
                return;
            }
            let Some(image_buf) = sample_buffer.image_buffer() else {
                return;
            };
            let raw_surface = unsafe { CVPixelBufferGetIOSurface(&image_buf) };
            if raw_surface.is_null() {
                return;
            }

            unsafe { CFRetain(raw_surface as *const c_void) };
            let io_surface = unsafe { &*raw_surface };

            let w = io_surface.width();
            let h = io_surface.height();
            if w == 0 || h == 0 {
                unsafe { CFRelease(raw_surface as *const c_void) };
                return;
            }

            // SCStream::updateConfiguration_completionHandler is asynchronous,
            // so 1-3 frames after a resize can still carry the old dimensions.
            // Drop them immediately instead of queuing a mismatched texture.
            if let Ok(expected) = self.ivars().expected_size.lock() {
                if (w as u32, h as u32) != *expected {
                    unsafe { CFRelease(raw_surface as *const c_void) };
                    return;
                }
            }

            let now = self.ivars().start_time.elapsed().as_secs_f64();
            let last_accepted = self
                .ivars()
                .last_accepted_ts
                .lock()
                .map(|t| *t)
                .unwrap_or(0.0);
            let within_dup_window = now - last_accepted < DUPLICATE_SKIP_WINDOW_SECS;
            let surface_hash = unsafe { sample_surface_hash(raw_surface, w, h) };

            // In windowed mode WindowServer composites duplicate window updates
            // at 60 Hz even when the game renders at 30 FPS. Skip those
            // duplicates while still letting static pause menus refresh at ~22 FPS.
            if within_dup_window {
                let dirty_empty = unsafe { sample_dirty_rects_empty(sample_buffer) };
                let same_pixels = surface_hash.is_some_and(|hash| {
                    self.ivars()
                        .last_frame_hash
                        .lock()
                        .map(|last| *last == hash)
                        .unwrap_or(false)
                });
                if dirty_empty || same_pixels {
                    unsafe { CFRelease(raw_surface as *const c_void) };
                    return;
                }
            }

            let desc = unsafe {
                MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                    MTLPixelFormat::BGRA8Unorm,
                    w,
                    h,
                    false,
                )
            };
            desc.setUsage(MTLTextureUsage::ShaderRead);

            let tex_opt = self
                .ivars()
                .device
                .newTextureWithDescriptor_iosurface_plane(&desc, io_surface, 0);

            unsafe { CFRelease(raw_surface as *const c_void) };

            let Some(tex) = tex_opt else {
                return;
            };

            if let Some(hash) = surface_hash {
                if let Ok(mut last_hash) = self.ivars().last_frame_hash.lock() {
                    *last_hash = hash;
                }
            }
            if let Ok(mut last_ts) = self.ivars().last_accepted_ts.lock() {
                *last_ts = now;
            }
            self.ivars().delivered.fetch_add(1, Ordering::Relaxed);
            if let Ok(mut guard) = self.ivars().frames.lock() {
                // Drop the oldest frame when the ring is full so a slow consumer can
                // never accumulate more than CAPTURE_QUEUE_CAPACITY frames of latency.
                if guard.len() >= CAPTURE_QUEUE_CAPACITY {
                    guard.pop_front();
                }
                guard.push_back(CapturedFrame {
                    texture: tex,
                    timestamp: now,
                });
            }
        }
    }
);

impl CaptureDelegate {
    fn new(
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        frames: Arc<Mutex<VecDeque<CapturedFrame>>>,
        delivered: Arc<AtomicU64>,
        expected_size: Arc<Mutex<(u32, u32)>>,
    ) -> Retained<Self> {
        let this = Self::alloc().set_ivars(DelegateIvars {
            device,
            frames,
            delivered,
            expected_size,
            last_frame_hash: Mutex::new(0),
            last_accepted_ts: Mutex::new(0.0),
            start_time: Instant::now(),
        });
        unsafe { msg_send![super(this), init] }
    }
}

pub struct ScreenCapture {
    stream: Retained<SCStream>,
    target_window: Retained<SCWindow>,
    _delegate: Retained<CaptureDelegate>,
    frames: Arc<Mutex<VecDeque<CapturedFrame>>>,
    delivered: Arc<AtomicU64>,
    /// Dimensions the stream is expected to deliver (post-cap). Written on
    /// `update_size` and read by the delegate to reject stale transition frames.
    expected_size: Arc<Mutex<(u32, u32)>>,
    window_id: u32,
    owner_pid: i32,
    /// Last `SCStreamConfiguration` capture surface dimensions (post-cap).
    last_capture_size: (u32, u32),
}

impl ScreenCapture {
    pub fn list_windows() -> Result<Vec<(Retained<SCWindow>, WindowInfo)>, String> {
        let (tx, rx) = mpsc::channel();
        let block = RcBlock::new(move |content: *mut SCShareableContent, err: *mut NSError| {
            if !err.is_null() {
                let e = unsafe { &*err };
                let _ = tx.send(Err(format!("SCShareableContent error: {:?}", e)));
                return;
            }
            if content.is_null() {
                let _ = tx.send(Err("Null SCShareableContent".to_string()));
                return;
            }
            let content = unsafe { Retained::retain(content).unwrap() };
            let _ = tx.send(Ok(content));
        });

        unsafe {
            SCShareableContent::getShareableContentWithCompletionHandler(&block);
        }

        let content = rx.recv_timeout(Duration::from_secs(5)).map_err(|_| {
            "Timeout waiting for Screen Recording permission / SCShareableContent"
        })??;

        let windows = unsafe { content.windows() };
        let mut result = Vec::new();
        for win in windows.iter() {
            let frame = unsafe { win.frame() };
            let w = frame.size.width as u32;
            let h = frame.size.height as u32;
            if w < 300 || h < 300 {
                continue;
            }
            let window_id = unsafe { win.windowID() };
            let owner_pid = unsafe {
                win.owningApplication()
                    .map(|a| a.processID())
                    .unwrap_or(0)
            };
            let title = unsafe { win.title() }
                .map(|s| s.to_string())
                .unwrap_or_default();
            let app_name = unsafe { win.owningApplication() }
                .map(|app| unsafe { app.applicationName() }.to_string())
                .unwrap_or_default();

            // Do NOT filter on an empty `title`: borderless fullscreen games
            // (Minecraft/LWJGL/SDL) often expose no title, and their window has
            // the same bounds as the display. Only drop known system/UI apps.
            if matches!(
                app_name.as_str(),
                "Dock"
                    | "Window Server"
                    | "Control Center"
                    | "SystemUIServer"
                    | "Notification Center"
                    | "Обои"
                    | "Wallpaper"
            ) {
                continue;
            }

            result.push((
                win.clone(),
                WindowInfo {
                    window_id,
                    owner_pid,
                    title,
                    app_name,
                    x: frame.origin.x,
                    y: frame.origin.y,
                    width: w,
                    height: h,
                },
            ));
        }
        Ok(result)
    }

    pub fn start(
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        window: Retained<SCWindow>,
        pixel_width: u32,
        pixel_height: u32,
        target_fps: u32,
    ) -> Result<Self, String> {
        // Cap the capture buffer at ~1440p (2200 px wide) on Retina displays. The presenter
        // upscales cleanly to the full CAMetalLayer, while the smaller capture surface cuts
        // GPU memory bandwidth substantially so fullscreen mode holds a locked 30 -> 60 FPS.
        let (capture_w, capture_h) = capture_dimensions(pixel_width, pixel_height);

        let filter = unsafe {
            SCContentFilter::initWithDesktopIndependentWindow(SCContentFilter::alloc(), &window)
        };
        let config = make_stream_config(capture_w, capture_h, target_fps);

        #[allow(clippy::arc_with_non_send_sync)]
        let frames = Arc::new(Mutex::new(VecDeque::with_capacity(CAPTURE_QUEUE_CAPACITY)));
        let delivered = Arc::new(AtomicU64::new(0));
        let expected_size = Arc::new(Mutex::new((capture_w, capture_h)));
        let delegate = CaptureDelegate::new(
            device,
            frames.clone(),
            delivered.clone(),
            expected_size.clone(),
        );

        let stream = unsafe {
            SCStream::initWithFilter_configuration_delegate(
                SCStream::alloc(),
                &filter,
                &config,
                None,
            )
        };

        let proto_delegate: &ProtocolObject<dyn SCStreamOutput> =
            ProtocolObject::from_ref(&*delegate);
        unsafe {
            stream
                .addStreamOutput_type_sampleHandlerQueue_error(
                    proto_delegate,
                    SCStreamOutputType::Screen,
                    None,
                )
                .map_err(|e| format!("Failed to add SCStreamOutput: {:?}", e))?;
        }

        let (tx, rx) = mpsc::channel();
        let start_block = RcBlock::new(move |err: *mut NSError| {
            if !err.is_null() {
                let e = unsafe { &*err };
                let _ = tx.send(Err(format!("SCStream start error: {:?}", e)));
            } else {
                let _ = tx.send(Ok(()));
            }
        });

        unsafe {
            stream.startCaptureWithCompletionHandler(Some(&start_block));
        }
        rx.recv_timeout(Duration::from_secs(5))
            .map_err(|_| "Timeout starting SCStream")??;

        let window_id = unsafe { window.windowID() };
        let owner_pid = unsafe {
            window.owningApplication()
                .map(|a| a.processID())
                .unwrap_or(0)
        };

        Ok(Self {
            stream,
            target_window: window,
            _delegate: delegate,
            frames,
            delivered,
            expected_size,
            window_id,
            owner_pid,
            last_capture_size: (capture_w, capture_h),
        })
    }

    /// Pops the oldest captured frame (FIFO). Together with the bounded 3-frame
    /// ring this lets `main` pace segment completion without dropping pending frames.
    pub fn pop_next_frame(&self) -> Option<CapturedFrame> {
        self.frames.lock().ok().and_then(|mut q| q.pop_front())
    }

    /// Number of captured frames currently queued (0..=3).
    pub fn queue_len(&self) -> usize {
        self.frames.lock().map(|q| q.len()).unwrap_or(0)
    }

    /// Total unique frames delivered by `SCStream` since capture started,
    /// including frames the bounded ring had to evict. Used for the HUD input
    /// FPS so backpressure never makes the reported source rate drop.
    pub fn delivered_frames(&self) -> u64 {
        self.delivered.load(Ordering::Relaxed)
    }

    pub fn window_id(&self) -> u32 {
        self.window_id
    }

    pub fn owner_pid(&self) -> i32 {
        self.owner_pid
    }

    /// Current post-cap capture surface dimensions matching the SCStream output.
    pub fn capture_size(&self) -> (u32, u32) {
        self.last_capture_size
    }

    /// Updates the stream configuration when the target window's pixel
    /// dimensions change by at least 2 px (e.g. fullscreen <-> windowed).
    pub fn update_size(&mut self, pixel_width: u32, pixel_height: u32, target_fps: u32) {
        let (new_w, new_h) = capture_dimensions(pixel_width, pixel_height);
        let (old_w, old_h) = self.last_capture_size;
        if new_w.abs_diff(old_w) < 2 && new_h.abs_diff(old_h) < 2 {
            return;
        }
        let new_config = make_stream_config(new_w, new_h, target_fps);
        unsafe {
            self.stream
                .updateConfiguration_completionHandler(&new_config, None);
        }
        self.last_capture_size = (new_w, new_h);
        if let Ok(mut expected) = self.expected_size.lock() {
            *expected = (new_w, new_h);
        }
        // Flush old-resolution frames still queued and invalidate the duplicate
        // fingerprint so the first post-resize frame is never skipped.
        if let Ok(mut frames) = self.frames.lock() {
            frames.clear();
        }
        if let Ok(mut hash) = self._delegate.ivars().last_frame_hash.lock() {
            *hash = 0;
        }
        println!(
            "[Capture] stream resized -> {}x{} px",
            new_w, new_h
        );
    }

    /// Returns current logical (x, y, width, height) of the captured window on screen.
    /// Prefers live WindowServer bounds because `SCWindow::frame()` is cached/stale.
    pub fn target_bounds(&self) -> (f64, f64, f64, f64) {
        if let Some(bounds) = crate::overlay::live_window_bounds(self.window_id) {
            return bounds;
        }
        let frame = unsafe { self.target_window.frame() };
        (
            frame.origin.x,
            frame.origin.y,
            frame.size.width,
            frame.size.height,
        )
    }
}

impl Drop for ScreenCapture {
    fn drop(&mut self) {
        unsafe {
            self.stream.stopCaptureWithCompletionHandler(None);
        }
    }
}
