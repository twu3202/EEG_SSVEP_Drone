package com.eegdrone.ssvepprobe

import android.Manifest
import android.app.Activity
import android.content.pm.PackageManager
import android.graphics.ImageFormat
import android.graphics.RectF
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.media.ImageReader
import android.os.Handler
import android.os.HandlerThread
import android.util.Log
import android.util.Size

/**
 * On-glasses capture. Plan B: the phone leaves the loop entirely.
 *
 * The glasses' own shutter button is unusable — YodaOS grabs it at system level and swaps to
 * the stock camera UI before any third-party app sees a KeyEvent. The temple touchpad DOES
 * deliver keys (a tap arrives as ENTER), so the hands-free trigger has to live here, and if
 * the trigger is on the glasses then the capture may as well be too: routing a shutter press
 * out to the phone and a photo back would need a glasses->phone channel we have never
 * confirmed exists for iOS.
 *
 * We grab LUMA ONLY (the Y plane of YUV_420_888). The detector downstream works on contrast,
 * so chroma is dead weight, and this skips JPEG encode + decode on both ends.
 */
class GlassCamera(private val activity: Activity) {

    data class Luma(val y: ByteArray, val w: Int, val h: Int, val rowStride: Int)

    /** Faces from the capture, normalised to the full frame (0..1, origin top-left). */
    @Volatile var lastFaces: List<RectF> = emptyList(); private set
    /** Face-detect support the HAL advertises: 0 none, 1 SIMPLE, 2 FULL. */
    var faceMode: Int = -1; private set
    /** How many faces the HAL will ever report. If a group yields one marker, this says whether
     *  the ceiling is the hardware or our own spacing filter. */
    var maxFaceCount: Int = -1; private set
    /** Diagnostics for the HUD: how many frames the stream ran, and where AE ended up. */
    var framesUsed: Int = 0; private set
    var aeStateSeen: Int = -1; private set

    /** How the sensor is mounted, degrees. ML Kit needs this to know which way is up; the ISP
     *  detector does not, which is exactly why the two disagreed. */
    fun sensorOrientation(): Int = try {
        val id = backCameraId()
        if (id == null) 0
        else manager().getCameraCharacteristics(id)
            .get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 0
    } catch (e: Exception) { 0 }

    private var thread: HandlerThread? = null
    private var handler: Handler? = null

    var lastError: String? = null; private set

    @Volatile var streaming = false; private set
    @Volatile private var busy = false
    private var streamSession: android.hardware.camera2.CameraCaptureSession? = null
    private var streamDevice: CameraDevice? = null
    private var streamReader: ImageReader? = null

    fun hasPermission(): Boolean =
        activity.checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED

    fun requestPermission() =
        activity.requestPermissions(arrayOf(Manifest.permission.CAMERA), 1)

    private fun manager() = activity.getSystemService(Activity.CAMERA_SERVICE) as CameraManager

    private fun backCameraId(): String? {
        val m = manager()
        // Prefer a back-facing camera; the glasses have exactly one and it looks forward, but
        // do not assume id "0" — enumerate.
        return m.cameraIdList.firstOrNull {
            m.getCameraCharacteristics(it).get(CameraCharacteristics.LENS_FACING) ==
                CameraCharacteristics.LENS_FACING_BACK
        } ?: m.cameraIdList.firstOrNull()
    }

    /**
     * Horizontal FOV in degrees, computed from the sensor rather than guessed.
     *
     * The phone-side prototype had to hardcode an estimate (70 deg) because Rokid publishes no
     * camera spec, and every overlay position depended on that guess. Camera2 exposes the
     * physical sensor size and the focal length, so here it is simply
     *     fov = 2 * atan(sensorWidth / (2 * focalLength))
     * which removes the single largest unknown in the camera->display mapping.
     */
    fun horizontalFovDeg(): Double? {
        return try {
            val id = backCameraId() ?: return null
            val c = manager().getCameraCharacteristics(id)
            val sensor = c.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE) ?: return null
            val focal = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)
                ?.firstOrNull() ?: return null
            Math.toDegrees(2.0 * kotlin.math.atan(sensor.width / (2.0 * focal)))
        } catch (e: Exception) { null }
    }

    /** Smallest offered YUV size at least `minW` wide — detection needs contrast, not pixels,
     *  and a smaller frame means a faster capture and a cheaper scan. */
    private fun pickSize(c: CameraCharacteristics, minW: Int): Size {
        val map = c.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
        val sizes = map?.getOutputSizes(ImageFormat.YUV_420_888)?.toList().orEmpty()
        return sizes.filter { it.width >= minW }.minByOrNull { it.width.toLong() * it.height }
            ?: sizes.maxByOrNull { it.width.toLong() * it.height }
            ?: Size(640, 480)
    }

    /**
     * Hardware face detection, via the camera ISP.
     *
     * Chosen over a bundled ML model on purpose. The blob detector it replaces had no concept of
     * an object — it scored texture — so pointing at one static thing produced a different set of
     * "objects" on every shot, and the marker jumped. A face detector is stable by construction:
     * the same face yields the same box.
     *
     * The ISP path costs nothing: no model file, no APK growth, no inference time, and — the
     * deciding factor — no dependency on Google Play services, which an AOSP Android Go device
     * like this one may well not have. `faceMode` reports on the HUD whether the HAL actually
     * offers it, so an unsupported device is obvious rather than looking like a detection
     * failure.
     */
    private fun configureFaceDetect(chars: CameraCharacteristics, req: CaptureRequest.Builder) {
        val modes = chars.get(CameraCharacteristics.STATISTICS_INFO_AVAILABLE_FACE_DETECT_MODES)
        faceMode = when {
            modes == null || modes.isEmpty() -> 0
            modes.contains(CameraCharacteristics.STATISTICS_FACE_DETECT_MODE_FULL) -> 2
            modes.contains(CameraCharacteristics.STATISTICS_FACE_DETECT_MODE_SIMPLE) -> 1
            else -> 0
        }
        maxFaceCount = chars.get(CameraCharacteristics.STATISTICS_INFO_MAX_FACE_COUNT) ?: -1
        if (faceMode > 0) {
            req.set(CaptureRequest.STATISTICS_FACE_DETECT_MODE,
                if (faceMode == 2) CameraCharacteristics.STATISTICS_FACE_DETECT_MODE_FULL
                else CameraCharacteristics.STATISTICS_FACE_DETECT_MODE_SIMPLE)
        }
    }

    /**
     * Face bounds arrive in ACTIVE ARRAY (sensor) coordinates. Normalising them against the full
     * active array — the first attempt — is wrong whenever the readout is a crop of it, and it
     * always is here: the sensor is not 16:9 but the stream is 640x360, so the HAL crops to hit
     * that aspect. Faces then came out systematically displaced, mostly vertically.
     *
     * SCALER_CROP_REGION says which part of the array this frame was actually read from, so
     * normalise against that. The HAL additionally centre-crops the region to the output aspect
     * if the two differ, which is undone here as well.
     */
    private fun readFaces(chars: CameraCharacteristics,
                          result: android.hardware.camera2.CaptureResult,
                          outW: Int, outH: Int) {
        val arr = chars.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE) ?: return
        val region = result.get(android.hardware.camera2.CaptureResult.SCALER_CROP_REGION)
            ?: android.graphics.Rect(0, 0, arr.width(), arr.height())

        // Region -> output aspect: the HAL centre-crops whichever axis is too long.
        var rx = region.left.toFloat(); var ry = region.top.toFloat()
        var rw = region.width().toFloat(); var rh = region.height().toFloat()
        if (outW > 0 && outH > 0) {
            val want = outW.toFloat() / outH
            val have = rw / rh
            if (have > want) { val nw = rh * want; rx += (rw - nw) / 2; rw = nw }
            else if (have < want) { val nh = rw / want; ry += (rh - nh) / 2; rh = nh }
        }

        val faces = result.get(android.hardware.camera2.CaptureResult.STATISTICS_FACES)
        lastFaces = faces?.mapNotNull { f ->
            val b = f.bounds ?: return@mapNotNull null
            RectF((b.left - rx) / rw, (b.top - ry) / rh, (b.right - rx) / rw, (b.bottom - ry) / rh)
        }.orEmpty()
    }

    /**
     * Open, run a short repeating stream until the image is worth using, then take one frame.
     *
     * The first version opened the camera, fired a single STILL_CAPTURE and closed. Two things
     * were wrong with that, and together they explain why pointing at one static object produced
     * a different answer every time:
     *
     *  1. RACE. The ImageReader delivers the frame before the TotalCaptureResult carrying the
     *     face rectangles, so the result was consumed with an empty face list and the pipeline
     *     silently fell back to blobs on every shot. The face path never actually ran.
     *
     *  2. COLD FRAME. A capture issued immediately after open is taken with 3A unconverged —
     *     exposure and focus still settling — so the IMAGE ITSELF differed shot to shot. And ISP
     *     face detection tracks across frames; handed a single cold frame it typically reports
     *     nothing at all.
     *
     * So: repeating request, wait for AE to converge (bounded by a frame budget so a HAL that
     * never reports CONVERGED cannot hang), keep the newest luma and the newest faces, and only
     * then finish. Both outputs now come from the same settled stream.
     */
    /**
     * Keep the camera streaming and hand out every settled frame.
     *
     * Single-shot capture made aiming miserable: you press, wait, and often get NOFACE or
     * OUT-OF-VIEW with no idea where to point next. Streaming lets the wearer SEE what is being
     * detected and frame it, which is the part a snapshot cannot give.
     *
     * The stimulus still freezes on trigger — a flickering target that tracks a moving face
     * would shift its retinal position throughout the decoding window, weakening the very
     * response being read. Live for aiming, frozen for decoding.
     */
    fun startStream(onFrame: (Luma) -> Unit) {
        if (streaming) return
        lastError = null
        if (!hasPermission()) { lastError = "no CAMERA permission"; return }
        val id = backCameraId() ?: run { lastError = "no camera id"; return }
        if (thread == null) {
            thread = HandlerThread("glasscam").also { it.start() }
            handler = Handler(thread!!.looper)
        }
        streaming = true
        try {
            val chars = manager().getCameraCharacteristics(id)
            val size = pickSize(chars, 640)
            val reader = ImageReader.newInstance(size.width, size.height, ImageFormat.YUV_420_888, 3)
            streamReader = reader
            reader.setOnImageAvailableListener({ r ->
                val img = r.acquireLatestImage() ?: return@setOnImageAvailableListener
                try {
                    // Drop frames while a detection is still running rather than queueing them:
                    // a backlog would only ever show the wearer where a face WAS.
                    if (!busy) {
                        val pl = img.planes[0]
                        val b = pl.buffer
                        val bytes = ByteArray(b.remaining()); b.get(bytes)
                        val l = Luma(bytes, img.width, img.height, pl.rowStride)
                        busy = true
                        activity.runOnUiThread { onFrame(l) }
                    }
                } catch (_: Exception) {
                } finally { img.close() }
            }, handler)

            @Suppress("MissingPermission")
            manager().openCamera(id, object : CameraDevice.StateCallback() {
                override fun onOpened(device: CameraDevice) {
                    streamDevice = device
                    device.createCaptureSession(listOf(reader.surface),
                        object : android.hardware.camera2.CameraCaptureSession.StateCallback() {
                            override fun onConfigured(session: android.hardware.camera2.CameraCaptureSession) {
                                streamSession = session
                                val req = device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW)
                                req.addTarget(reader.surface)
                                req.set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO)
                                req.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
                                configureFaceDetect(chars, req)
                                // The repeating request carried a null callback, so the ISP's
                                // face rectangles were computed and then thrown away every
                                // frame. They cost nothing extra — the hardware produces them
                                // as part of the capture — which makes them the right detector
                                // for the live preview, with the heavier model kept for the
                                // one-off committed selection.
                                session.setRepeatingRequest(req.build(),
                                    object : android.hardware.camera2.CameraCaptureSession.CaptureCallback() {
                                        override fun onCaptureCompleted(
                                            cs: android.hardware.camera2.CameraCaptureSession,
                                            rq: CaptureRequest,
                                            result: android.hardware.camera2.TotalCaptureResult
                                        ) { readFaces(chars, result, size.width, size.height) }
                                    }, handler)
                            }
                            override fun onConfigureFailed(session: android.hardware.camera2.CameraCaptureSession) {
                                lastError = "stream configure failed"; stopStream()
                            }
                        }, handler)
                }
                override fun onDisconnected(device: CameraDevice) { stopStream() }
                override fun onError(device: CameraDevice, error: Int) {
                    lastError = "camera error $error"; stopStream()
                }
            }, handler)
        } catch (e: Exception) {
            lastError = e.message; streaming = false
        }
    }

    /** Call when a frame has been fully processed, so the next one is accepted. */
    fun frameDone() { busy = false }

    fun stopStream() {
        streaming = false; busy = false
        try { streamSession?.stopRepeating(); streamSession?.close() } catch (_: Exception) {}
        try { streamDevice?.close() } catch (_: Exception) {}
        try { streamReader?.close() } catch (_: Exception) {}
        streamSession = null; streamDevice = null; streamReader = null
    }

    fun capture(onResult: (Luma?) -> Unit) {
        lastError = null
        if (!hasPermission()) { lastError = "no CAMERA permission"; onResult(null); return }
        val id = backCameraId()
        if (id == null) { lastError = "no camera id"; onResult(null); return }

        if (thread == null) {
            thread = HandlerThread("glasscam").also { it.start() }
            handler = Handler(thread!!.looper)
        }

        try {
            val chars = manager().getCameraCharacteristics(id)
            val size = pickSize(chars, 640)
            val reader = ImageReader.newInstance(size.width, size.height, ImageFormat.YUV_420_888, 3)

            var latest: Luma? = null
            var frames = 0
            var aeState = -1
            var finished = false
            var dev: CameraDevice? = null
            var sess: android.hardware.camera2.CameraCaptureSession? = null

            fun finish(err: String?) {
                if (finished) return
                finished = true
                if (err != null) lastError = err
                framesUsed = frames; aeStateSeen = aeState
                try { sess?.stopRepeating(); sess?.close() } catch (_: Exception) {}
                try { dev?.close() } catch (_: Exception) {}
                try { reader.close() } catch (_: Exception) {}
                val l = latest
                activity.runOnUiThread { onResult(l) }
            }

            reader.setOnImageAvailableListener({ r ->
                val img = r.acquireLatestImage() ?: return@setOnImageAvailableListener
                try {
                    val plane = img.planes[0]                 // Y = luminance
                    val buf = plane.buffer
                    val bytes = ByteArray(buf.remaining())
                    buf.get(bytes)
                    latest = Luma(bytes, img.width, img.height, plane.rowStride)
                } catch (_: Exception) {
                } finally { img.close() }
            }, handler)

            @Suppress("MissingPermission")
            manager().openCamera(id, object : CameraDevice.StateCallback() {
                override fun onOpened(device: CameraDevice) {
                    dev = device
                    try {
                        device.createCaptureSession(listOf(reader.surface),
                            object : android.hardware.camera2.CameraCaptureSession.StateCallback() {
                                override fun onConfigured(session: android.hardware.camera2.CameraCaptureSession) {
                                    sess = session
                                    val req = device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW)
                                    req.addTarget(reader.surface)
                                    req.set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO)
                                    req.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
                                    configureFaceDetect(chars, req)
                                    lastFaces = emptyList()
                                    session.setRepeatingRequest(req.build(),
                                        object : android.hardware.camera2.CameraCaptureSession.CaptureCallback() {
                                            override fun onCaptureCompleted(
                                                s: android.hardware.camera2.CameraCaptureSession,
                                                rq: CaptureRequest,
                                                result: android.hardware.camera2.TotalCaptureResult
                                            ) {
                                                frames++
                                                readFaces(chars, result, size.width, size.height)
                                                aeState = result.get(
                                                    android.hardware.camera2.CaptureResult.CONTROL_AE_STATE) ?: -1
                                                val converged =
                                                    aeState == android.hardware.camera2.CaptureResult.CONTROL_AE_STATE_CONVERGED ||
                                                    aeState == android.hardware.camera2.CaptureResult.CONTROL_AE_STATE_FLASH_REQUIRED
                                                // Give the ISP a few settled frames to find and
                                                // lock onto faces before reading them off.
                                                val enough = frames >= MIN_FRAMES &&
                                                    (converged || frames >= MAX_FRAMES)
                                                if (enough && latest != null) finish(null)
                                            }
                                        }, handler)
                                    // Hard stop: a HAL that never converges must not leave the
                                    // camera open on a 49 g device.
                                    handler?.postDelayed({
                                        finish(if (latest == null) "no frame in 3 s" else null)
                                    }, 3000)
                                }
                                override fun onConfigureFailed(session: android.hardware.camera2.CameraCaptureSession) {
                                    finish("session configure failed")
                                }
                            }, handler)
                    } catch (e: Exception) {
                        finish("createSession: ${e.message}")
                    }
                }
                override fun onDisconnected(device: CameraDevice) { dev = device; finish("disconnected") }
                override fun onError(device: CameraDevice, error: Int) { dev = device; finish("camera error $error") }
            }, handler)
        } catch (e: Exception) {
            Log.e("SSVEPProbe", "capture failed", e)
            lastError = e.message ?: "capture threw"
            onResult(null)
        }
    }

    companion object {
        private const val MIN_FRAMES = 8      // let 3A and the face tracker settle
        private const val MAX_FRAMES = 45     // ~1.5 s at 30 fps, then take what we have
    }
}

/**
 * Dependency-free "what looks like a thing" detector, run ONLY on the part of the frame the
 * glasses can actually draw on.
 *
 * Two things learned on the device drove this rewrite:
 *
 *  1. The camera is ~93 deg wide and the waveguide only ~24 deg, so the displayable window is
 *     the central ~20% of the frame. The first version scanned the whole image on a 40x30 grid,
 *     which left the displayable part covered by roughly 8x8 cells — far too coarse to resolve
 *     anything — while spending most of its effort on regions that could never be drawn. Crop
 *     first, then scan: every detection is displayable by construction and the grid resolution
 *     goes where it is needed.
 *
 *  2. Scoring by gradient magnitude alone finds EDGES, not objects. A patterned wall scores
 *     highly; a pale mug on a pale table barely registers. Center-surround — how different a
 *     patch is from its own neighbourhood — is much closer to "this stands out as a thing", and
 *     is the classic saliency formulation for exactly this reason.
 *
 * Still deliberately not ML: what makes this useful or not is the geometry and the ranking, and
 * those are worth getting right before a model hides them.
 */
object BlobDetect {

    private const val GX = 48
    private const val GY = 36

    /** Pixel rect of the frame region that the display can cover, in tangent space so it stays
     *  correct for a lens this wide (a linear angle approximation is poor at 93 deg). */
    fun cropRect(w: Int, h: Int, camFovDeg: Double, dispFovHDeg: Double, dispFovVDeg: Double): android.graphics.Rect {
        val tanCamH = kotlin.math.tan(Math.toRadians(camFovDeg / 2))
        val tanCamV = tanCamH * h / w
        val fx = (kotlin.math.tan(Math.toRadians(dispFovHDeg / 2)) / tanCamH).coerceIn(0.05, 1.0)
        val fy = (kotlin.math.tan(Math.toRadians(dispFovVDeg / 2)) / tanCamV).coerceIn(0.05, 1.0)
        val cw = (w * fx).toInt().coerceAtLeast(32)
        val ch = (h * fy).toInt().coerceAtLeast(32)
        return android.graphics.Rect((w - cw) / 2, (h - ch) / 2, (w + cw) / 2, (h + ch) / 2)
    }

    /**
     * @param thrK threshold in standard deviations above the mean saliency. Lower finds more.
     * @return boxes normalised to the CROP (0..1, origin top-left), best first.
     */
    fun detect(f: GlassCamera.Luma, crop: android.graphics.Rect, maxN: Int, thrK: Float): List<RectF> {
        val cw = crop.width(); val ch = crop.height()
        val cellW = cw / GX; val cellH = ch / GY
        if (cellW < 1 || cellH < 1) return emptyList()

        val mean = FloatArray(GX * GY)
        for (gy in 0 until GY) for (gx in 0 until GX) {
            var sum = 0L; var n = 0
            var y = crop.top + gy * cellH
            val yEnd = crop.top + (gy + 1) * cellH
            while (y < yEnd) {
                val row = y * f.rowStride
                var x = crop.left + gx * cellW
                val xEnd = crop.left + (gx + 1) * cellW
                while (x < xEnd) {
                    val idx = row + x
                    if (idx >= 0 && idx < f.y.size) { sum += (f.y[idx].toInt() and 0xFF); n++ }
                    x++
                }
                y++
            }
            mean[gy * GX + gx] = if (n > 0) sum.toFloat() / n else 0f
        }

        // Center-surround: how far this cell sits from the average of a ring around it. Objects
        // differ from their background; texture on a uniform surface does not.
        val R = 4
        val sal = FloatArray(GX * GY)
        for (gy in 0 until GY) for (gx in 0 until GX) {
            var sum = 0f; var n = 0
            for (dy in -R..R) for (dx in -R..R) {
                if (kotlin.math.abs(dx) < R && kotlin.math.abs(dy) < R) continue   // ring only
                val x = gx + dx; val y = gy + dy
                if (x in 0 until GX && y in 0 until GY) { sum += mean[y * GX + x]; n++ }
            }
            val surround = if (n > 0) sum / n else mean[gy * GX + gx]
            val centre = mean[gy * GX + gx]
            // Local edge energy still counts — an object usually has both: it differs from its
            // surroundings AND has structure of its own.
            val gxg = if (gx + 1 < GX) kotlin.math.abs(mean[gy * GX + gx + 1] - centre) else 0f
            val gyg = if (gy + 1 < GY) kotlin.math.abs(mean[(gy + 1) * GX + gx] - centre) else 0f
            sal[gy * GX + gx] = kotlin.math.abs(centre - surround) + 0.5f * (gxg + gyg)
        }

        val avg = sal.average().toFloat()
        val sd = kotlin.math.sqrt(sal.map { (it - avg) * (it - avg) }.average()).toFloat()
            .coerceAtLeast(1e-3f)
        val thr = avg + thrK * sd

        val seen = BooleanArray(GX * GY)
        data class Comp(var x0: Int, var y0: Int, var x1: Int, var y1: Int, var n: Int, var s: Float)
        val comps = ArrayList<Comp>()
        for (gy in 0 until GY) for (gx in 0 until GX) {
            val start = gy * GX + gx
            if (seen[start] || sal[start] < thr) continue
            val c = Comp(gx, gy, gx, gy, 0, 0f)
            val stack = ArrayDeque<Int>(); stack.addLast(start); seen[start] = true
            while (stack.isNotEmpty()) {
                val i = stack.removeLast()
                val x = i % GX; val y = i / GX
                c.x0 = minOf(c.x0, x); c.x1 = maxOf(c.x1, x)
                c.y0 = minOf(c.y0, y); c.y1 = maxOf(c.y1, y)
                c.n++; c.s += sal[i]
                for (d in intArrayOf(-1, 1, -GX, GX)) {
                    val j = i + d
                    if (j < 0 || j >= GX * GY) continue
                    if (d == -1 && x == 0) continue
                    if (d == 1 && x == GX - 1) continue
                    if (!seen[j] && sal[j] >= thr) { seen[j] = true; stack.addLast(j) }
                }
            }
            comps.add(c)
        }

        return comps
            .filter { it.n >= 2 }
            .filter { (it.x1 - it.x0 + 1) * (it.y1 - it.y0 + 1) < GX * GY * 40 / 100 }
            // Rank by mean saliency times compactness: a tight, strongly-distinct blob beats a
            // sprawling smear of moderately-distinct cells, which is what a real object is.
            .sortedByDescending {
                val area = ((it.x1 - it.x0 + 1) * (it.y1 - it.y0 + 1)).toFloat()
                (it.s / it.n) * (it.n / area)
            }
            .take(maxN)
            .map {
                RectF(it.x0.toFloat() / GX, it.y0.toFloat() / GY,
                      (it.x1 + 1).toFloat() / GX, (it.y1 + 1).toFloat() / GY)
            }
    }
}
