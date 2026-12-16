use std::ffi::c_void;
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
    latest: Arc<Mutex<Option<CapturedFrame>>>,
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
            if let Ok(mut guard) = self.ivars().latest.lock() {
                *guard = Some(CapturedFrame {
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
        latest: Arc<Mutex<Option<CapturedFrame>>>,
    ) -> Retained<Self> {
        let this = Self::alloc().set_ivars(DelegateIvars {
            device,
            latest,
            start_time: Instant::now(),
        });
        unsafe { msg_send![super(this), init] }
    }
}

pub struct ScreenCapture {
    stream: Retained<SCStream>,
    target_window: Retained<SCWindow>,
    _delegate: Retained<CaptureDelegate>,
    latest: Arc<Mutex<Option<CapturedFrame>>>,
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

            if matches!(
                app_name.as_str(),
                "Dock"
                    | "Window Server"
                    | "Control Center"
                    | "SystemUIServer"
                    | "Notification Center"
                    | "Обои"
                    | "Wallpaper"
                    | ""
            ) || title.is_empty()
            {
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
        if capture_w > 2200 && capture_w > 0 {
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

        let latest = Arc::new(Mutex::new(None));
        let delegate = CaptureDelegate::new(device, latest.clone());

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
            latest,
            window_id,
            owner_pid,
        })
    }

    pub fn take_latest(&self) -> Option<CapturedFrame> {
        self.latest.lock().ok().and_then(|mut g| g.take())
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
