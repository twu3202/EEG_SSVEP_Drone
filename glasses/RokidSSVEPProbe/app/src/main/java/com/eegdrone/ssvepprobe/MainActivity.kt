package com.eegdrone.ssvepprobe

import android.app.Activity
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.util.Log
import android.view.WindowManager
import java.io.File

/**
 * Rokid Glasses SSVEP probe — measure the display, then flicker on it.
 *
 * Everything is settable from adb, so a measurement session needs no rebuild:
 *
 *   adb shell am start -n com.eegdrone.ssvepprobe/.MainActivity \
 *       --es freqs "8.571,10,12,15" --ei targets 4 --ef bright 160 --ei seconds 60
 *
 * On exit (or after `seconds`) it writes every vsync interval to
 *   /sdcard/Android/data/com.eegdrone.ssvepprobe/files/frames_<ts>.csv
 * Pull it with `adb pull` and histogram it — a mean and a std hide bimodal frame timing,
 * which is precisely the failure mode that quietly ruins SSVEP.
 *
 * Reporting the refresh rate is the POINT of this app, so we report it three ways and let
 * them disagree: what the Display object claims, what modes it offers, and what the vsync
 * timestamps actually did.
 */
class MainActivity : Activity() {

    private lateinit var view: ProbeView
    private lateinit var cam: GlassCamera
    private var detThr = 0.9f
    private var detMode = "auto"
    private var faceRotation = 270
    private var detMaxN = 12
    private var tMin = 1.8
    private var tMax = 3.0
    private var vScale = 1.0
    private var eyeBias = 0.15
    private var gapDeg = 4.5
    private var offX = 0.0
    private var offY = 0.0
    private val handler = Handler(Looper.getMainLooper())

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        Breadcrumb.init(this)
        // Log the entry point BEFORE anything else can restart us: an unexpected onCreate is
        // itself the symptom we are chasing, and its intent says who caused it.
        Breadcrumb.add("onCreate action=${intent?.action} data=${intent?.data}")

        // Keep the panel on and at a fixed brightness. Any adaptive-brightness or dimming
        // behaviour would amplitude-modulate the stimulus behind our back.
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        window.attributes = window.attributes.apply { screenBrightness = 1.0f }

        // Default set: 60/7, 10, 12, 15 — the refresh-locked four from the desktop stimulus.
        // A malformed parameter must not leave this empty, or the render loop divides by
        // zero on the first frame.
        var freqs = (str("freqs") ?: "")
            .split(",").mapNotNull { it.trim().toDoubleOrNull() }
            .filter { it > 0.0 }.toDoubleArray()
        // 12 frequencies, 8.0-15.7 Hz in 0.7 steps — the set from the desktop stimulus. No
        // second harmonic of any target lands on another. These are NOT refresh-locked at
        // 59.84 Hz, which is fine: the greyscale test showed this panel renders a real sampled
        // sinusoid, and sinusoidal stimulation has no whole-frames-per-cycle requirement.
        if (freqs.isEmpty()) freqs = DoubleArray(12) { 8.0 + 0.7 * it }
        // Joint frequency-phase modulation: 0.5*pi steps, matching the desktop stimulus.
        val phases = DoubleArray(freqs.size) { (it % 4) * 0.5 * Math.PI }
        val nTargets = int("targets", freqs.size).coerceIn(1, 12)
        // During a real EEG epoch the HUD must be off: it is a static bright patch that adds
        // light to a see-through display and is exactly the fixation bait that pulls the eyes
        // off the target. On by default for measurement runs, `--ei hud 0` for recordings.
        val hud = int("hud", 1) != 0
        val bright = int("bright", 255).coerceIn(1, 255)
        val tileFrac = (str("tile")?.toFloatOrNull() ?: 0.80f).toDouble()
        val syncFlashMs = int("flashms", 500).toLong()
        val seconds = int("seconds", 0)

        // floor>0 keeps a sinusoid out of the dithered dark end (see ProbeView.Config.floor).
        val floor = int("floor", 0).coerceIn(0, 254)
        // Detector knobs, settable from the deeplink so they can be tuned on the head instead
        // of via a rebuild-and-reinstall round trip through the phone.
        detThr = (str("thr")?.toFloatOrNull() ?: 0.9f)
        detMode = (str("det") ?: "hw").trim().lowercase()
        // 270 was found by the ML Kit rotation probe on this hardware and confirmed on the
        // glasses (rot=270 in the HUD); keep it settable in case another unit differs.
        faceRotation = int("rot", 270)
        // int8=1 swaps in the quantised model (100 KB vs 227 KB, typically a few times faster);
        // crop=1 runs only the far-field pass. Both are on the URL so latency can be traded for
        // range on the head, without a rebuild.
        YuNetFaces.cropOnly = int("croponly", 0) != 0
        detMaxN = int("maxn", 12).coerceIn(1, 12)
        tMin = str("tmin")?.toDoubleOrNull() ?: 1.8
        tMax = str("tmax")?.toDoubleOrNull() ?: 3.0
        vScale = str("vscale")?.toDoubleOrNull() ?: 1.0
        // Camera-to-eye parallax is real, depth dependent (about 0.8 deg at 1.5 m, 2.3 deg at
        // 0.5 m) and unmeasurable without a depth sensor, so a constant is the honest ceiling —
        // but it has to be tunable, and these were hardcoded zeros.
        offX = str("offx")?.toDoubleOrNull() ?: 0.0
        offY = str("offy")?.toDoubleOrNull() ?: 0.0
        eyeBias = str("eyebias")?.toDoubleOrNull() ?: 0.35
        gapDeg = str("gap")?.toDoubleOrNull() ?: 3.5

        val wave = (str("wave") ?: "square").trim().lowercase()
            .let { if (it in setOf("square", "sine", "ramp", "idle", "aim")) it else "square" }

        // boxes=x,y,w,h;x,y,w,h;...  in DISPLAY pixels, from the phone's detector.
        val boxes = (str("boxes") ?: "").split(";").mapNotNull { spec ->
            val p = spec.split(",").mapNotNull { it.trim().toIntOrNull() }
            if (p.size == 4 && p[2] > 0 && p[3] > 0)
                android.graphics.Rect(p[0], p[1], p[0] + p[2], p[1] + p[3]) else null
        }
        val style = (str("style") ?: "fill").trim().lowercase()
        val ringPx = int("ring", 10).coerceIn(1, 60)

        val d = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) display
                else @Suppress("DEPRECATION") windowManager.defaultDisplay
        val claimed = d?.let { dd ->
            val modes = dd.supportedModes.joinToString("/") { "%.0f".format(it.refreshRate) }
            "%.2fHz %dx%d [%s]".format(dd.refreshRate, dd.mode.physicalWidth,
                                       dd.mode.physicalHeight, modes)
        } ?: "unknown"

        view = ProbeView(this, ProbeView.Config(
            freqs = freqs, phases = phases, nTargets = nTargets,
            tileFrac = tileFrac, brightness = bright, syncFlashMs = syncFlashMs, hud = hud,
            wave = wave, claimed = claimed, floor = floor.coerceAtMost(bright - 1),
            boxes = boxes, style = style, ringPx = ringPx))
        setContentView(view)

        cam = GlassCamera(this)
        // Do NOT request the permission here. Showing a system dialog during onCreate was one
        // of the suspects for the mid-capture restart, and asking on first use keeps the
        // startup path clean enough to reason about.
        // Aiming is the mode this is for; static is the deliberate detour. Without the camera
        // there is nothing to aim with, so that case starts static instead of showing an empty
        // screen forever.
        view.staticMode = !cam.hasPermission()
        view.camStatus = if (cam.hasPermission()) "aiming..." else "CAM: NO-PERM (swipe=static, tap=ask)"
        Breadcrumb.add("perm=${cam.hasPermission()}")
        Thread {
            Breadcrumb.add(YuNetFaces.selfTest(this))
            runOnUiThread { if (cam.hasPermission()) startAiming() }
        }.start()

        reportDisplay(freqs)

        if (seconds > 0) {
            handler.postDelayed({ finish() }, seconds * 1000L)
        }
    }

    /** Catch every physical key the glasses deliver, and name it on the HUD.
     *
     * dispatchKeyEvent rather than onKeyDown: it sees the event before the view hierarchy or
     * any default handling, so keys that would otherwise be consumed still get logged. We
     * report and then pass the event on — swallowing the volume keys would be rude, and we do
     * not yet know which code the camera button uses, or whether it arrives at all. */
    override fun dispatchKeyEvent(event: android.view.KeyEvent): Boolean {
        if (event.action == android.view.KeyEvent.ACTION_DOWN) {
            val name = android.view.KeyEvent.keyCodeToString(event.keyCode)
            view.lastKey = "$name (${event.keyCode})"
            Breadcrumb.add("KEY $name(${event.keyCode})")
            // The glasses' own shutter button never gets here — YodaOS grabs it at system level
            // and swaps to the stock camera UI. The temple touchpad does arrive, as ENTER (a
            // tap first emits NOTIFICATION, then ENTER), so that is the hands-free control we
            // actually have. Cycling the waveform from it means square/sine/ramp can be compared
            // on the head without a phone round-trip and without rebuilding anything.
            when (event.keyCode) {
                // Tap = the main action: shoot, find things, flicker on them.
                android.view.KeyEvent.KEYCODE_ENTER,
                android.view.KeyEvent.KEYCODE_DPAD_CENTER -> { toggleLock(); return true }
                // Left/right — the swipe confirmed to arrive on this hardware — drops vision
                // entirely: plain flickering grid, camera off, for stimulus work that has
                // nothing to do with detection.
                android.view.KeyEvent.KEYCODE_DPAD_LEFT,
                android.view.KeyEvent.KEYCODE_DPAD_RIGHT -> { toggleStatic(); return true }
                // Up/down were going to nudge the vertical offset live, but the touchpad never
                // delivers those codes on this hardware — verified by watching the HUD's KEY
                // line while swiping. Offsets are set from the URL instead, which is cheap
                // because changing only the deeplink needs no APK reinstall.
            }
        }
        return super.dispatchKeyEvent(event)
    }


    /** Vertical FOV the content band covers. Assumed isotropic with the horizontal (same
     *  pixels per degree both ways), which is the likely truth and is the one number here that
     *  nothing on the device can tell us — tune `vscale` if overlays look vertically stretched. */
    private fun dispFovV(): Double {
        val top = view.contentTopPx(); val bot = view.contentBottomPx()
        val w = view.width.takeIf { it > 0 } ?: 480
        return DISPLAY_FOV_DEG * (bot - top).toDouble() / w * vScale
    }

    /** Detection rect (normalised within the crop) -> fixed-size display target at its centre.
     *
     * The crop was cut to exactly the display's field of view, so this is a plain scale. Target
     * SIZE still comes from the clamp rather than the object: an SSVEP target must be foveated
     * at a sane angular size, it is not an outline, and sizing it to the object is what produced
     * a hollow square larger than the screen the first time round. */
    private fun mapToDisplay(r: android.graphics.RectF): android.graphics.Rect? {
        val dispW = view.width.takeIf { it > 0 } ?: 480
        val top = view.contentTopPx(); val bot = view.contentBottomPx()
        val dispPxPerDeg = dispW / DISPLAY_FOV_DEG

        // Put the marker where the eye will GO, not at the box's centroid. A face box spans
        // forehead to chin, so its centre sits around the nose — but people fixate the eyes,
        // roughly 35-40% down from the top. Marking the centroid therefore reads as low, and
        // for SSVEP it also matters materially: the flicker has to land where the fovea will
        // actually be.
        val cyNorm = r.centerY() - eyeBias * r.height()
        val cx = (r.centerX() * dispW + offX).toInt()
        val cy = (top + cyNorm * (bot - top) + offY).toInt()
        val objDeg = minOf(r.width() * DISPLAY_FOV_DEG, r.height() * dispFovV())
        val side = (objDeg.coerceIn(tMin, tMax) * dispPxPerDeg).toInt()

        val out = android.graphics.Rect(cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)
        // Require only the CENTRE to be inside, then clamp. Demanding the whole marker fit threw
        // away every face near the edge of an already narrow 24 degree window — a marker clipped
        // by the border still points unambiguously at its face, whereas a discarded one points
        // at nothing.
        if (cx < 0 || cx > dispW || cy < top || cy > bot) return null
        out.left = out.left.coerceAtLeast(0); out.right = out.right.coerceAtMost(dispW)
        out.top = out.top.coerceAtLeast(top); out.bottom = out.bottom.coerceAtMost(bot)
        if (out.width() < 8 || out.height() < 8) return null
        return out
    }

    /** Greedy minimum-separation filter. Restored from the phone-side prototype, where it was
     *  dropped in the move on-device: neighbouring flicker leaking into the same foveal region
     *  is the classic reason dense SSVEP layouts stop being separable, so overlapping targets
     *  are not merely ugly, they are undecodable. Input is best-first, so this keeps the
     *  strongest of any cluster. */



    private fun spaceOut(boxes: List<android.graphics.Rect>): List<android.graphics.Rect> {
        val dispW = view.width.takeIf { it > 0 } ?: 480
        // Separation is its own constraint, not a function of target size. Tying it to tMax
        // meant asking for bigger markers silently demanded 7.2 degrees between them — on a 24
        // degree display that leaves room for about three, and a greedy filter then discarded
        // every neighbouring face in a group. Published dense spellers sit targets ~3.5 degrees
        // apart, so this is still conservative; it just no longer moves when the size does.
        val minGap = gapDeg * (dispW / DISPLAY_FOV_DEG)
        val out = ArrayList<android.graphics.Rect>()
        for (b in boxes) {
            val clash = out.any {
                val dx = (it.centerX() - b.centerX()).toDouble()
                val dy = (it.centerY() - b.centerY()).toDouble()
                kotlin.math.hypot(dx, dy) < minGap
            }
            if (!clash) out.add(b)
        }
        return out
    }

    /** Aiming <-> locked. Aiming streams and outlines; locked freezes those boxes and flickers
     *  them. The freeze is not an optimisation, it is what makes the stimulus decodable. */
    private fun toggleLock() {
        if (view.boxesNow == null) {
            val pv = view.previewBoxes
            view.boxesNow = pv                       // freeze exactly what is on screen
            view.resetPhase()
            cam.stopStream()
            Breadcrumb.add("LOCK n=${pv.size}")
            view.camStatus = "LOCKED n=${pv.size} refining..."
            if (detMode != "hw") refineOnLock()
        } else {
            view.boxesNow = null
            Breadcrumb.add("UNLOCK -> aiming")
            startAiming()
        }
    }

    private fun startAiming() {
        view.camStatus = "aiming..."
        cam.startStream { luma -> onFrame(luma) }
    }

    /**
     * One frame, entirely in UPRIGHT (display-aligned) coordinates.
     *
     * The buffer arrives landscape (640x360) and needs a 270 degree turn to stand up, which puts
     * upright at 360x640 — portrait, matching the 480x640 display surface. Mixing the two frames
     * was the bug: a crop taken across the buffer's width was actually cutting along the
     * display's vertical axis, so most of the visible scene fell "out of view", and boxes handed
     * to the display carried a quarter-turn of error.
     */
    private fun onFrame(luma: GlassCamera.Luma) {
        val swap = faceRotation == 90 || faceRotation == 270
        val uW = if (swap) luma.h else luma.w
        val uH = if (swap) luma.w else luma.h

        // The sensor FOV is measured across the BUFFER's width. After the turn, that axis is
        // upright's height, so the two FOVs swap with the axes.
        val sensorFov = cam.horizontalFovDeg() ?: 93.0
        val tanH = kotlin.math.tan(Math.toRadians(sensorFov / 2))
        val bufFovV = 2 * Math.toDegrees(kotlin.math.atan(tanH * luma.h / luma.w))
        val uFovH = if (swap) bufFovV else sensorFov
        val uFovV = if (swap) sensorFov else bufFovV

        val crop = uprightCrop(uW, uH, uFovH, uFovV)
        // Live preview runs on the ISP's own face rectangles. They cost nothing — the hardware
        // produces them alongside every frame — where YuNet measured prep=243 run=568 per
        // capture. Looser boxes are an acceptable trade while merely AIMING; the accurate model
        // is spent once, on the committed selection.
        val faces = if (detMode == "yunet") YuNetFaces.detect(this, luma, crop, faceRotation, uW, uH)
                    else cam.lastFaces.map { toUpright(it, faceRotation) }

        // Upright-normalised -> normalised within the crop -> display pixels.
        // Report the two filters SEPARATELY. "face=2 n=1" cannot say whether the lost face fell
        // outside the display's narrow window or was suppressed as too close to its neighbour,
        // and those have opposite fixes.
        val onScreen = toDisplay(faces, crop, uW, uH)
        view.previewBoxes = spaceOut(onScreen)
        view.camStatus = "face=${faces.size} vis=${onScreen.size} n=${view.previewBoxes.size}" +
            " max=${cam.maxFaceCount} gap=$gapDeg offy=${offY.toInt()}"
        cam.frameDone()
    }

    /** Buffer-normalised -> upright-normalised. The ISP reports faces in sensor/buffer space,
     *  and everything downstream now lives in upright space; this is the inverse of the map the
     *  sampler uses. */
    private fun toUpright(r: android.graphics.RectF, rotation: Int): android.graphics.RectF =
        when (rotation) {
            90  -> android.graphics.RectF(1f - r.bottom, r.left, 1f - r.top, r.right)
            180 -> android.graphics.RectF(1f - r.right, 1f - r.bottom, 1f - r.left, 1f - r.top)
            270 -> android.graphics.RectF(r.top, 1f - r.right, r.bottom, 1f - r.left)
            else -> r
        }

    /** Refine the frozen selection with the accurate model — one inference, once, at the moment
     *  the choice actually matters. */
    private fun refineOnLock() {
        val old = detMode
        detMode = "yunet"
        cam.capture { luma ->
            detMode = old
            if (luma == null) return@capture
            val swap = faceRotation == 90 || faceRotation == 270
            val uW = if (swap) luma.h else luma.w
            val uH = if (swap) luma.w else luma.h
            val sensorFov = cam.horizontalFovDeg() ?: 93.0
            val tanH = kotlin.math.tan(Math.toRadians(sensorFov / 2))
            val bufFovV = 2 * Math.toDegrees(kotlin.math.atan(tanH * luma.h / luma.w))
            val crop = uprightCrop(uW, uH, if (swap) bufFovV else sensorFov,
                                            if (swap) sensorFov else bufFovV)
            val f = YuNetFaces.detect(this, luma, crop, faceRotation, uW, uH)
            val boxes = spaceOut(toDisplay(f, crop, uW, uH))
            if (boxes.isNotEmpty()) {
                view.boxesNow = boxes
                view.resetPhase()
                view.camStatus = "LOCKED yunet n=${boxes.size} run=${YuNetFaces.runMs}"
                Breadcrumb.add("refine n=${boxes.size}")
            }
        }
    }

    private fun toDisplay(faces: List<android.graphics.RectF>, crop: android.graphics.Rect,
                          uW: Int, uH: Int): List<android.graphics.Rect> =
        faces.mapNotNull { f ->
            val x0 = (f.left * uW - crop.left) / crop.width()
            val x1 = (f.right * uW - crop.left) / crop.width()
            val y0 = (f.top * uH - crop.top) / crop.height()
            val y1 = (f.bottom * uH - crop.top) / crop.height()
            val cx = (x0 + x1) / 2; val cy = (y0 + y1) / 2
            if (cx < 0f || cx > 1f || cy < 0f || cy > 1f) null
            else android.graphics.RectF(x0, y0, x1, y1)
        }.mapNotNull { mapToDisplay(it) }

    /** The part of the upright frame the waveguide can cover, in upright pixels. Tangent space,
     *  because a linear angle approximation is poor at 93 degrees. */
    private fun uprightCrop(uW: Int, uH: Int, uFovH: Double, uFovV: Double): android.graphics.Rect {
        fun frac(disp: Double, cam: Double) =
            (kotlin.math.tan(Math.toRadians(disp / 2)) /
             kotlin.math.tan(Math.toRadians(cam / 2))).coerceIn(0.05, 1.0)
        val cw = (uW * frac(DISPLAY_FOV_DEG, uFovH)).toInt().coerceAtLeast(32)
        val ch = (uH * frac(dispFovV(), uFovV)).toInt().coerceAtLeast(32)
        return android.graphics.Rect((uW - cw) / 2, (uH - ch) / 2, (uW + cw) / 2, (uH + ch) / 2)
    }

    private fun toggleStatic() {
        view.staticMode = !view.staticMode
        if (view.staticMode) {
            cam.stopStream()                      // camera off: no reason to burn power or heat
            view.boxesNow = null
            view.resetPhase()
            view.camStatus = "STATIC (fixed grid)"
        } else {
            startAiming()
        }
        Breadcrumb.add("static=${view.staticMode}")
    }

    private fun cycleWave() {
        val order = listOf("square", "sine", "ramp", "idle")
        val next = order[(order.indexOf(view.waveNow).coerceAtLeast(0) + 1) % order.size]
        view.waveNow = next
        Log.i(TAG, "wave -> $next")
    }

    /** A second deeplink arrives when the phone has finished detection and wants to replace
     *  the placeholder session with real boxes. singleTop routes it here instead of stacking a
     *  new Activity; recreate() re-runs onCreate so every parameter is re-read. */
    override fun onNewIntent(intent: android.content.Intent) {
        super.onNewIntent(intent)
        Breadcrumb.add("onNewIntent data=${intent.data}")
        setIntent(intent)
        recreate()
    }

    override fun onRequestPermissionsResult(rc: Int, perms: Array<out String>, res: IntArray) {
        super.onRequestPermissionsResult(rc, perms, res)
        val ok = res.firstOrNull() == android.content.pm.PackageManager.PERMISSION_GRANTED
        Breadcrumb.add("permResult granted=$ok")
        view.camStatus = if (ok) "CAM: ready" else "CAM: DENIED"
    }

    override fun onPause() {
        // Never leave the camera streaming in the background: continuous capture plus inference
        // is the worst case for a 49 g device's battery and thermals.
        cam.stopStream(); super.onPause(); Breadcrumb.add("onPause")
    }
    override fun onResume() { super.onResume(); Breadcrumb.add("onResume") }

    /** Read a parameter from EITHER an adb intent extra or a deeplink query parameter.
     *
     * Two entry points, because there are two ways to reach this app and only one of them
     * needs a cable:
     *   adb:      am start ... --es freqs "10,12"
     *   deeplink: ssvepprobe://run?freqs=10,12      <- CXR-L openApp(activityName:url:)
     *
     * Extras win when both are present. Everything arrives as a string from a URI, so we
     * parse rather than trusting getIntExtra. */
    private fun str(key: String): String? =
        intent.getStringExtra(key) ?: intent.data?.getQueryParameter(key)

    private fun int(key: String, def: Int): Int {
        intent.extras?.let { if (it.containsKey(key)) return it.getInt(key, def) }
        return intent.data?.getQueryParameter(key)?.trim()?.toIntOrNull() ?: def
    }

    /** What the SYSTEM claims, before we measure anything. Log only — the numbers that
     *  matter come from the vsync timestamps in ProbeView. */
    private fun reportDisplay(freqs: DoubleArray) {
        // boxes=x,y,w,h;x,y,w,h;...  in DISPLAY pixels, from the phone's detector.
        val boxes = (str("boxes") ?: "").split(";").mapNotNull { spec ->
            val p = spec.split(",").mapNotNull { it.trim().toIntOrNull() }
            if (p.size == 4 && p[2] > 0 && p[3] > 0)
                android.graphics.Rect(p[0], p[1], p[0] + p[2], p[1] + p[3]) else null
        }
        val style = (str("style") ?: "fill").trim().lowercase()
        val ringPx = int("ring", 10).coerceIn(1, 60)

        val d = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) display
                else @Suppress("DEPRECATION") windowManager.defaultDisplay
        val claimed = d?.refreshRate ?: 0f
        Log.i(TAG, "=== Rokid Glasses display probe ===")
        Log.i(TAG, "Display.getRefreshRate() = $claimed Hz")
        d?.supportedModes?.forEach {
            Log.i(TAG, "  mode ${it.modeId}: ${it.physicalWidth}x${it.physicalHeight}" +
                    " @ ${it.refreshRate} Hz")
        }
        // Which requested frequencies divide the claimed refresh exactly? Those are the ones
        // whose square wave repeats bit-identically every cycle, with no frame-quantisation
        // jitter smearing the spectral peak.
        if (claimed > 20f) {
            freqs.forEach { f ->
                val framesPerCycle = claimed / f
                val exact = kotlin.math.abs(framesPerCycle - Math.round(framesPerCycle)) < 1e-3
                Log.i(TAG, "  %.3f Hz -> %.3f frames/cycle %s".format(
                    f, framesPerCycle, if (exact) "EXACT" else "<-- not refresh-locked"))
            }
        }
    }

    override fun onDestroy() {
        dumpFrames()
        super.onDestroy()
    }

    private fun dumpFrames() {
        val xs = view.intervalsMs()
        if (xs.isEmpty()) return
        val st = view.stats()
        val dir = getExternalFilesDir(null) ?: return
        val f = File(dir, "frames_${System.currentTimeMillis()}.csv")
        f.bufferedWriter().use { w ->
            w.write("# measured_fps,%.4f\n".format(st.fps))
            w.write("# jitter_ms,%.4f\n".format(st.jitterMs))
            w.write("# worst_ms,%.4f\n".format(st.worstMs))
            w.write("# frames,%d\n".format(st.frames))
            w.write("interval_ms\n")
            xs.forEach { w.write("%.6f\n".format(it)) }
        }
        Log.i(TAG, "measured ${st.fps} Hz, jitter ${st.jitterMs} ms -> ${f.absolutePath}")
    }

    companion object {
        private const val TAG = "SSVEPProbe"
        // 30 deg diagonal on a 4:3 frame -> 24 deg horizontal.
        private const val DISPLAY_FOV_DEG = 24.0
    }
}
