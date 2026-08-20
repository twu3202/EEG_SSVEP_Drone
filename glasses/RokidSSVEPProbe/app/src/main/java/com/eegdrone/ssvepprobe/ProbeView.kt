package com.eegdrone.ssvepprobe

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.view.Choreographer
import android.view.View
import java.util.ArrayDeque

/**
 * Frame-accurate SSVEP flicker + display timing probe for Rokid Glasses.
 *
 * Two jobs, deliberately in one view:
 *
 *  1. MEASURE. Nobody publishes the refresh rate of these glasses — the JBD panel family can
 *     run to 480 Hz, but what YodaOS actually configures is undocumented, and the one figure
 *     floating around online ("60 Hz") is from Rokid Max, a different product. So we timestamp
 *     every vsync and report the truth.
 *
 *  2. STIMULATE. Render a square-wave flicker that is correct enough to drive a real VEP, so
 *     the same run that measures the display also gives a photodiode something to look at.
 *
 * Timing model, copied deliberately from the desktop stimulus (src/ssvep/stimulus.py):
 * luminance is a function of the WALL CLOCK, never of a frame counter.
 *
 *     lum(t) = sign(sin(2*pi*f*t + phi))
 *
 * A dropped frame therefore costs a sliver of amplitude but never shifts frequency or phase.
 * That property matters far more here than on a monitor: if the glasses thermally throttle
 * mid-session (plausible — a large flickering patch is the worst case for a 49 g device), a
 * frame-counter design would silently drift in frequency, while this one just dims a little.
 *
 * The clock is Choreographer's frameTimeNanos, i.e. the VSYNC timestamp of the frame being
 * produced, not System.nanoTime() at draw time. The frame reaches the eye a fixed number of
 * vsyncs later, which is a CONSTANT phase offset — harmless, and measured away by the
 * photodiode anyway.
 */
class ProbeView(context: Context, private val cfg: Config) : View(context) {

    data class Config(
        val freqs: DoubleArray,
        val phases: DoubleArray,
        val nTargets: Int,
        val tileFrac: Double,      // tile edge as a fraction of the shorter content axis
        val brightness: Int,       // 0..255 green level when a tile is ON
        val syncFlashMs: Long,     // opening full-field flash, marks t0 for the photodiode
        val hud: Boolean,          // off during real recordings — see MainActivity
        val wave: String,          // "square" | "sine" | "ramp" | "idle"
        val claimed: String,       // what the Display object claims, shown ON SCREEN
        // DC floor for the sinusoid. Measured on the real glasses: the greyscale is genuine
        // (16 distinct steps, smooth at 0.5 Hz) but the darkest ~12% is visibly dithered. A
        // full-depth sinusoid spends roughly a quarter of every cycle down in that dithered
        // region, and if the dither is TEMPORAL its carrier tends to sit at refresh/2 or
        // refresh/4 — 30 or 15 Hz — and 15 Hz is one of our targets. Modulating between
        // `floor` and `brightness` instead of 0 and `brightness` keeps the stimulus out of
        // there entirely, trading some modulation depth for a clean spectrum.
        val floor: Int,
        // Object-anchored mode. Boxes are in DISPLAY pixels (the 480x640 surface), sent from
        // the phone after it ran detection on a glasses photo. Empty => fixed D-pad grid.
        val boxes: List<Rect>,
        // "fill" paints the whole box; "ring" paints only a border. Ring exists because in
        // object-anchored use the flicker sits ON a real object seen through the waveguide,
        // and a filled patch fights that object's own texture for contrast. A thick ring
        // keeps the modulated area but leaves the object itself visible.
        val style: String,
        val ringPx: Int,
    )

    /** One vsync interval, in nanoseconds. */
    private val intervals = ArrayDeque<Long>()
    private val allIntervals = ArrayList<Long>(120_000)

    private var t0Nanos = 0L
    private var lastFrameNanos = 0L
    var frames = 0L; private set

    private val tilePaint = Paint().apply { isAntiAlias = false }
    private val hudPaint = Paint().apply {
        isAntiAlias = true; color = Color.rgb(0, 170, 60); textSize = 15f
    }
    private val framePaint = Paint().apply {
        isAntiAlias = false; style = Paint.Style.STROKE; strokeWidth = 1f
        color = Color.rgb(0, 90, 35)
    }

    /** Rokid's rendering guidance: the usable content band is y in [80, 560] of a 480x640
     *  surface, and BLACK IS TRANSPARENT — we only ever add light, never subtract it. */
    /** Display FOV in degrees across the full surface width — only used to scale the reticle. */
    private val DEG_PER_SCREEN_W = 24.0

    private val contentTop = 80
    private val contentBottom = 560

    private val callback = object : Choreographer.FrameCallback {
        override fun doFrame(frameTimeNanos: Long) {
            if (t0Nanos == 0L) t0Nanos = frameTimeNanos
            if (lastFrameNanos != 0L) {
                val dt = frameTimeNanos - lastFrameNanos
                intervals.addLast(dt)
                if (intervals.size > 600) intervals.removeFirst()
                allIntervals.add(dt)
            }
            lastFrameNanos = frameTimeNanos
            frames++
            nowNanos = frameTimeNanos
            invalidate()
            Choreographer.getInstance().postFrameCallback(this)
        }
    }
    private var nowNanos = 0L

    /** Last physical key seen, shown on the HUD. Whether the glasses' own camera button ever
     *  reaches a third-party app is undocumented — YodaOS may well swallow it to launch the
     *  system camera. Printing every keycode that arrives is the cheapest way to find out, and
     *  if one does arrive it becomes the hands-free trigger for capture. */
    var lastKey: String = "none"

    /** Live waveform, seeded from the config but switchable from the touchpad. */
    /** Boxes set at runtime by on-glasses capture; overrides the ones from the deeplink. */
    var boxesNow: List<Rect>? = null
    /** One-line capture/detect status for the HUD. */
    var camStatus: String = ""

    /** Live detections while aiming. These FLICKER, exactly as the locked ones do — the only
     *  difference between aiming and locked is that these follow the face while those are
     *  frozen. Rendering them static was the wrong call: the concern that motivated it, a
     *  stimulus moving during the decoding window, applies to the LOCKED state, and hiding the
     *  flicker until then makes it impossible to see the thing working while framing it. */
    @Volatile var previewBoxes: List<Rect> = emptyList()

    /** Static mode: the fixed grid, no camera, no detection — the plain SSVEP stimulus. */
    @Volatile var staticMode = false

    var waveNow: String = ""
        get() = if (field.isEmpty()) cfg.wave else field

    override fun onAttachedToWindow() {
        super.onAttachedToWindow()
        Choreographer.getInstance().postFrameCallback(callback)
    }

    override fun onDetachedFromWindow() {
        Choreographer.getInstance().removeFrameCallback(callback)
        super.onDetachedFromWindow()
    }

    /** Restart the phase reference. Calibration trials must be phase-aligned, because JFPM
     *  carries information in the phase and eTRCA/TDCA average trials into a template. */
    fun resetPhase() { t0Nanos = nowNanos }

    fun contentTopPx() = (contentTop * height / 640).coerceAtLeast(0)
    fun contentBottomPx() = (contentBottom * height / 640).coerceAtMost(height)

    // ------------------------------------------------------------------ stats
    data class Stats(val fps: Double, val jitterMs: Double, val worstMs: Double,
                     val frames: Long, val dropped: Int)

    fun stats(): Stats {
        if (intervals.size < 2) return Stats(0.0, 0.0, 0.0, frames, 0)
        val xs = intervals.toLongArray()
        val mean = xs.average()
        val sd = kotlin.math.sqrt(xs.sumOf { val d = it - mean; d * d } / xs.size)
        // A "drop" is an interval longer than 1.5x the median — one missed vsync or more.
        val med = xs.sorted()[xs.size / 2]
        val dropped = xs.count { it > med * 3 / 2 }
        return Stats(1e9 / mean, sd / 1e6, xs.max() / 1e6, frames, dropped)
    }

    /** Static greyscale staircase — the test that decides square-vs-sine.
     *
     * Judging greyscale on a tile flickering at 8-15 Hz does not work: at those rates the
     * visual system integrates over many frames, so a sampled sinusoid and a square wave
     * both just look like "flicker". The question has to be asked STATICALLY.
     *
     * Three bands, top to bottom:
     *   coarse  16 steps across the full range   - how many levels survive at all?
     *   fine    16 steps in the darkest 12%      - dithering and banding show up here first
     *   slow    one tile breathing at 0.5 Hz     - slow enough to actually perceive as smooth
     *
     * If the panel fakes greys by dithering across frames, the fine band will look grainy or
     * will crush to a couple of levels, and the slow tile will step rather than glide. That
     * would rule out sampled-sinusoid stimulation, which in turn caps the target count at the
     * four refresh-locked frequencies 60/n in band. */
    private fun drawRamp(canvas: Canvas, top: Int, boxH: Int, w: Int, t: Double) {
        val n = 16
        val bandH = boxH / 4
        val cw = w / n
        for (i in 0 until n) {
            tilePaint.color = Color.rgb(0, i * 255 / (n - 1), 0)            // coarse 0..255
            canvas.drawRect(Rect(i * cw, top, (i + 1) * cw, top + bandH), tilePaint)
            tilePaint.color = Color.rgb(0, i * 2, 0)                        // fine 0..30
            canvas.drawRect(Rect(i * cw, top + bandH, (i + 1) * cw, top + 2 * bandH), tilePaint)
        }
        // 0.5 Hz: one full breath every 2 s, far below flicker fusion, so smoothness is
        // directly perceivable rather than being averaged away.
        val lum = 0.5 * (1.0 + kotlin.math.sin(2 * Math.PI * 0.5 * t))
        tilePaint.color = Color.rgb(0, (cfg.brightness * lum).toInt(), 0)
        canvas.drawRect(Rect(w / 4, top + 2 * bandH + 12, 3 * w / 4, top + 4 * bandH - 12), tilePaint)
    }

    /** Object-anchored flicker: one target per detected box, at the position the phone sent.
     *
     * The boxes arrive already mapped into display pixels — the phone owns the camera->display
     * transform because only the phone knows the photo geometry. Registration does NOT have to
     * be tight: a 3-5 degree patch with a degree or two of error still lands on the object well
     * enough to be unambiguous, and SSVEP only needs the flicker foveated, not aligned. That
     * tolerance is the whole reason this is tractable without eye tracking or depth. */
    private fun drawBoxes(canvas: Canvas, t: Double, boxes: List<Rect>) {
        for ((i, b) in boxes.withIndex()) {
            val f = cfg.freqs[i % cfg.freqs.size]
            val phi = cfg.phases[i % cfg.phases.size]
            val s0 = kotlin.math.sin(2 * Math.PI * f * t + phi)
            val lum = if (waveNow == "sine") 0.5 * (1.0 + s0) else if (s0 >= 0) 1.0 else 0.0
            val level = (cfg.floor + ((cfg.brightness - cfg.floor) * lum).toInt()).coerceIn(0, 255)
            tilePaint.color = Color.rgb(0, level, 0)
            if (cfg.style == "ring") {
                val r = cfg.ringPx
                canvas.drawRect(Rect(b.left, b.top, b.right, b.top + r), tilePaint)
                canvas.drawRect(Rect(b.left, b.bottom - r, b.right, b.bottom), tilePaint)
                canvas.drawRect(Rect(b.left, b.top + r, b.left + r, b.bottom - r), tilePaint)
                canvas.drawRect(Rect(b.right - r, b.top + r, b.right, b.bottom - r), tilePaint)
            } else {
                canvas.drawRect(b, tilePaint)
            }
        }
    }

    /** Calibration mode: a static reticle at dead centre plus, after a capture, ONLY the
     *  detection nearest the frame centre.
     *
     * "The rings land in random places" has two possible causes that look identical through the
     * waveguide — the detector is picking noise, or the camera->display geometry is off — and no
     * amount of staring at twelve flickering rings separates them. Aiming the reticle at a
     * chosen object removes the detector's judgement from the loop: whatever is under the
     * crosshair is what gets detected, so if its ring does not come back ON the crosshair, the
     * error is geometric and its size and direction can be read straight off. */
    private fun drawAim(canvas: Canvas, top: Int, boxH: Int, w: Int, t: Double) {
        val cx = w / 2; val cy = top + boxH / 2
        val arm = (0.9 * (w / DEG_PER_SCREEN_W)).toInt().coerceAtLeast(8)
        framePaint.color = Color.rgb(0, 120, 45)
        canvas.drawLine((cx - arm).toFloat(), cy.toFloat(), (cx + arm).toFloat(), cy.toFloat(), framePaint)
        canvas.drawLine(cx.toFloat(), (cy - arm).toFloat(), cx.toFloat(), (cy + arm).toFloat(), framePaint)
        val b = boxesNow?.minByOrNull {
            val dx = it.centerX() - cx; val dy = it.centerY() - cy; dx * dx + dy * dy
        } ?: return
        val s0 = kotlin.math.sin(2 * Math.PI * cfg.freqs[0] * t)
        val lum = if (s0 >= 0) 1.0 else 0.0
        tilePaint.color = Color.rgb(0, (cfg.floor + (cfg.brightness - cfg.floor) * lum).toInt()
            .coerceIn(0, 255), 0)
        val r = cfg.ringPx
        canvas.drawRect(Rect(b.left, b.top, b.right, b.top + r), tilePaint)
        canvas.drawRect(Rect(b.left, b.bottom - r, b.right, b.bottom), tilePaint)
        canvas.drawRect(Rect(b.left, b.top + r, b.left + r, b.bottom - r), tilePaint)
        canvas.drawRect(Rect(b.right - r, b.top + r, b.right, b.bottom - r), tilePaint)
    }

    private fun drawHud(canvas: Canvas, top: Int) {
        if (!cfg.hud) return
        val st = stats()
        val lines = listOf(
            "claim ${cfg.claimed}  ${waveNow} ${cfg.floor}-${cfg.brightness}  box=${cfg.boxes.size}",
            "KEY: $lastKey   $camStatus",
            "meas %.2f Hz  jit %.2f  worst %.1f  drop %d  n=%d".format(
                st.fps, st.jitterMs, st.worstMs, st.dropped, st.frames),
            histogram())
        var y = (top - 8 - (lines.size - 1) * 17).coerceAtLeast(14).toFloat()
        for (line in lines) { canvas.drawText(line, 8f, y, hudPaint); y += 17f }
    }

    /** Whole-session distribution of frame intervals, as multiples of the base vsync period.
     *
     * A mean and a std hide the failure mode that actually matters. "58.6 Hz, jitter 4.8 ms"
     * is consistent with two very different displays: one that runs at a steady 58.6 Hz, and
     * one that runs at a rock-solid 60 Hz but drops 3% of its frames. The first is fine; the
     * second is fine too, differently — and a genuinely SMEARED distribution (intervals that
     * are NOT integer multiples) would be fatal, because then no wall-clock stimulus can be
     * trusted. Only the histogram tells them apart, and without a cable there is no CSV, so
     * it has to be on screen. */
    private fun histogram(): String {
        if (allIntervals.size < 30) return "..."
        val base = allIntervals.sorted()[allIntervals.size / 2].toDouble()   // median = 1 vsync
        if (base <= 0) return "?"
        val buckets = IntArray(5)
        var offGrid = 0
        for (v in allIntervals) {
            val k = v / base
            val n = Math.round(k).toInt()
            // >15% away from an integer multiple means the interval is not vsync-quantised.
            if (kotlin.math.abs(k - n) > 0.15) offGrid++
            if (n in 1..4) buckets[n]++ else if (n >= 5) buckets[0]++
        }
        val tot = allIntervals.size.toDouble()
        val sb = StringBuilder("%.2fms:".format(base / 1e6))
        for (n in 1..4) if (buckets[n] > 0) sb.append(" ${n}x%.1f%%".format(100 * buckets[n] / tot))
        if (buckets[0] > 0) sb.append(" 5x+%.1f%%".format(100 * buckets[0] / tot))
        if (offGrid > 0) sb.append("  OFFGRID %.1f%%".format(100 * offGrid / tot))
        return sb.toString()
    }

    /** Every vsync interval seen so far, in milliseconds — dumped to CSV for offline analysis
     *  (a mean and a std hide bimodal timing, which is exactly the failure mode that kills
     *  SSVEP). */
    fun intervalsMs(): DoubleArray = DoubleArray(allIntervals.size) { allIntervals[it] / 1e6 }

    // ---------------------------------------------------------------- drawing
    override fun onDraw(canvas: Canvas) {
        canvas.drawColor(Color.BLACK)          // transparent on the waveguide
        val t = (nowNanos - t0Nanos) / 1e9

        // Opening full-field flash: an unambiguous t0 edge for a photodiode taped to the
        // lens, so the EEG recording can be aligned to the stimulus without trusting any
        // clock sync between the glasses, the cap and the laptop.
        if (cfg.syncFlashMs > 0 && t * 1000 < cfg.syncFlashMs) {
            canvas.drawColor(Color.rgb(0, cfg.brightness, 0))
            return
        }

        val w = width; val h = height
        val top = (contentTop * h / 640).coerceAtLeast(0)
        val bot = (contentBottom * h / 640).coerceAtMost(h)
        val boxH = bot - top

        if (waveNow == "idle") { drawHud(canvas, top); return }
        if (waveNow == "aim") { drawAim(canvas, top, boxH, w, t); drawHud(canvas, top); return }
        if (waveNow == "ramp") { drawRamp(canvas, top, boxH, w, t); drawHud(canvas, top); return }
        // Once a capture has run, its result is the whole truth: an EMPTY list means "looked,
        // found no face", and the correct thing to show for that is nothing. Falling through to
        // the fixed grid here would put four flickering tiles on screen that correspond to no
        // object at all — indistinguishable, through the waveguide, from a successful detection.
        // Static mode ignores every camera-derived box and falls through to the fixed grid
        // below: pure stimulus, for SSVEP work that has nothing to do with vision.
        // Explicit modes, no fall-through. Previously an EMPTY preview list dropped through to
        // the fixed grid below, so "aiming, no face in view" rendered identically to the static
        // stimulus — which is why the app looked like it booted into static mode and needed
        // several swipes to escape. It was already aiming; it just had nothing to show.
        if (!staticMode) {
            val live = boxesNow ?: previewBoxes
            if (live.isNotEmpty()) drawBoxes(canvas, t, live)
            drawHud(canvas, top)
            return
        }
        val captured = if (staticMode) null else boxesNow
        if (captured != null) { drawBoxes(canvas, t, captured); drawHud(canvas, top); return }
        val pv = if (staticMode) emptyList() else previewBoxes
        if (pv.isNotEmpty()) { drawBoxes(canvas, t, pv); drawHud(canvas, top); return }
        if (cfg.boxes.isNotEmpty()) { drawBoxes(canvas, t, cfg.boxes); drawHud(canvas, top); return }
        val n = cfg.nTargets
        val grid = if (n <= 1) 1 else if (n <= 8) 3 else 4
        val cell = (minOf(w, boxH) * 0.96 / grid).toInt()
        val s = (cell * cfg.tileFrac).toInt()
        val cx = w / 2; val cy = top + boxH / 2

        // Same D-pad layout as the desktop stimulus so the two are directly comparable.
        val cells = when {
            n <= 1 -> listOf(0 to 0)
            n <= 4 -> listOf(1 to 0, 1 to 2, 0 to 1, 2 to 1)
            n <= 8 -> listOf(1 to 0, 2 to 0, 0 to 1, 2 to 1, 0 to 0, 0 to 2, 1 to 2, 2 to 2)
            else -> listOf(0 to 0, 1 to 0, 2 to 0, 3 to 0, 0 to 1, 3 to 1,
                           0 to 2, 3 to 2, 0 to 3, 1 to 3, 2 to 3, 3 to 3)
        }

        for (i in 0 until minOf(n, cells.size)) {
            val f = cfg.freqs[i % cfg.freqs.size]
            val phi = cfg.phases[i % cfg.phases.size]
            val s0 = kotlin.math.sin(2 * Math.PI * f * t + phi)
            // Square is the stronger stimulus but on a 60 Hz panel only refresh-locked
            // frequencies (60/n) stay bit-identical cycle to cycle. Sampled sinusoid works at
            // ANY frequency — that is how the 40-target benchmark fits 8.0-15.8 Hz onto 60 Hz
            // — but it needs real greyscale. If this panel fakes greys with temporal
            // dithering, sine will look banded and the modulation depth will collapse; that
            // is exactly what `wave=sine` is here to find out.
            // Static mode is the plain stimulus, and there it must be a SQUARE wave with no DC
            // floor: a sinusoid held above `floor` modulates brightness smoothly and reads as
            // "getting brighter and dimmer" rather than flickering, which is both weaker as a
            // VEP driver and not what this mode is for. The floor exists to dodge the panel's
            // dithered dark end during sinusoidal stimulation; a square wave never lingers
            // there.
            val sq = staticMode || waveNow != "sine"
            val lum = if (sq) (if (s0 >= 0) 1.0 else 0.0) else 0.5 * (1.0 + s0)
            val flr = if (staticMode) 0 else cfg.floor
            val level = flr + ((cfg.brightness - flr) * lum).toInt()
            val (col, row) = cells[i]
            val x = (cx + (col - (grid - 1) / 2.0) * cell - s / 2).toInt()
            val y = (cy + (row - (grid - 1) / 2.0) * cell - s / 2).toInt()
            if (level > 0) {
                tilePaint.color = Color.rgb(0, level.coerceIn(0, 255), 0)
                canvas.drawRect(Rect(x, y, x + s, y + s), tilePaint)
            } else {
                // Outline only, so you can see where an OFF target is without adding light
                // into the modulated area — drawing anything inside the tile would freeze
                // part of it and cut the effective contrast driving the response.
                canvas.drawRect(Rect(x, y, x + s, y + s), framePaint)
            }
        }

        drawHud(canvas, top)
    }
}
