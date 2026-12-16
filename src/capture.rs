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
    SCContentFilter, SCShareableContent, SCStream, SCStreamConfiguration, SCStreamFrameInfoStatus,
    SCStreamOutput, SCStreamOutputType, SCWindow,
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

            let ts = self.ivars().start_time.elapsed().as_secs_f64();
            self.ivars().delivered.fetch_add(1, Ordering::Relaxed);
            if let Ok(mut guard) = self.ivars().frames.lock() {
                // Drop the oldest frame when the ring is full so a slow consumer can
                // never accumulate more than CAPTURE_QUEUE_CAPACITY frames of latency.
                if guard.len() >= CAPTURE_QUEUE_CAPACITY {
                    guard.pop_front();
                }
                guard.push_back(CapturedFrame {
                    texture: tex,
                    timestamp: ts,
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
    ) -> Retained<Self> {
        let this = Self::alloc().set_ivars(DelegateIvars {
            device,
            frames,
            delivered,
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
    window_id: u32,
    owner_pid: i32,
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
        let mut capture_w = pixel_width;
        let mut capture_h = pixel_height;
        if capture_w > 2200 {
            let scale = 2200.0 / capture_w as f64;
            capture_w = 2200;
            capture_h = ((capture_h as f64 * scale).round() as u32).max(2);
        }
        capture_w = (capture_w & !1).max(2);
        capture_h = (capture_h & !1).max(2);

        let filter = unsafe {
            SCContentFilter::initWithDesktopIndependentWindow(SCContentFilter::alloc(), &window)
        };
        let config = unsafe { SCStreamConfiguration::new() };
        unsafe {
            config.setWidth(capture_w as usize);
            config.setHeight(capture_h as usize);
            config.setPixelFormat(0x42475241); // 'BGRA'
            config.setQueueDepth(2);
            config.setShowsCursor(false);
            let interval = objc2_core_media::CMTime {
                value: 1,
                timescale: target_fps.max(1) as i32,
                flags: objc2_core_media::CMTimeFlags(1),
                epoch: 0,
            };
            config.setMinimumFrameInterval(interval);
        }

        #[allow(clippy::arc_with_non_send_sync)]
        let frames = Arc::new(Mutex::new(VecDeque::with_capacity(CAPTURE_QUEUE_CAPACITY)));
        let delivered = Arc::new(AtomicU64::new(0));
        let delegate = CaptureDelegate::new(device, frames.clone(), delivered.clone());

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
            window_id,
            owner_pid,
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

    /// Returns current logical (x, y, width, height) of the captured window on screen
    pub fn target_bounds(&self) -> (f64, f64, f64, f64) {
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
