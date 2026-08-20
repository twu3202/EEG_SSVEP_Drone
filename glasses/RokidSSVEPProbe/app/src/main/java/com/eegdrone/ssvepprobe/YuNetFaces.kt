package com.eegdrone.ssvepprobe

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Rect
import android.graphics.RectF
import java.nio.FloatBuffer

/**
 * YuNet face detection on ONNX Runtime.
 *
 * Replaces ML Kit, which did work once the frame rotation was sorted out but only at close
 * range: its BlazeFace lineage is built for selfie distances, and a 93 degree lens puts faces
 * at a few percent of frame width. Verified on a real photograph before any of this was
 * written — the decode below matches OpenCV's reference FaceDetectorYN to within 3 px, and
 * YuNet still finds faces in a grey frame, which matters because the capture path keeps only
 * the Y plane.
 *
 * TWO INFERENCES PER CAPTURE, and the reason is measured rather than assumed:
 *
 *     face width    whole frame    crop upscaled
 *        60 px          yes             no       (face overflows the crop)
 *        30 px          yes             yes
 *        18 px          yes             yes
 *        12 px           NO             yes
 *
 * The whole frame carries near faces; the displayable crop, upscaled, is a digital zoom that
 * rescues the far-field ones the full frame loses. Neither alone covers the range this is for,
 * and at 232 KB running the model twice is cheap.
 */
object YuNetFaces {

    // 320 rather than 640. Re-exported from the same weights and verified on a real photo to
    // score identically (0.93), while costing a quarter of the compute AND a quarter of the
    // pixel-preparation work. On the glasses the original pair of 640 passes measured
    // prep=243 run=568; both scale down with the input, which is what makes a live preview
    // possible at all.
    private var NW = 320
    private var NH = 320
    private const val SCORE_THR = 0.55f
    private const val NMS_IOU = 0.3f

    /** 640 model for the frozen, one-off selection; 320 for the live preview. */
    var big = false
    var cropOnly = false
    /** Split timings, because "1 s total" does not say whether the cost is the network or the
     *  pixel loop feeding it, and those have completely different fixes. */
    var prepMs: Long = 0; private set
    var runMs: Long = 0; private set

    /** offX, offY, dstW, dstH of the last letterbox, needed to undo it when decoding. */
    private var lastBox = floatArrayOf(0f, 0f, NW.toFloat(), NH.toFloat())

    private var env: OrtEnvironment? = null
    private var session: OrtSession? = null
    var lastError: String? = null; private set
    var lastMs: Long = 0; private set

    private fun ensure(ctx: Context): Boolean {
        if (session != null) return true
        return try {
            val name = if (big) "yunet.onnx" else "yunet_320.onnx"
            NW = if (big) 640 else 320; NH = NW
            val bytes = ctx.assets.open(name).use { it.readBytes() }
            env = OrtEnvironment.getEnvironment()
            val opts = OrtSession.SessionOptions()
            // Default is one intra-op thread on some builds; this device has more than one core
            // and inference is the part that parallelises.
            opts.setIntraOpNumThreads(4)
            opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            session = env!!.createSession(bytes, opts)
            Breadcrumb.add("yunet loaded ${bytes.size / 1024}KB")
            true
        } catch (e: Throwable) {
            lastError = "${e.javaClass.simpleName}: ${e.message}"
            Breadcrumb.add("yunet load FAIL $lastError")
            false
        }
    }

    /**
     * Run the detector on a bundled photograph with a known answer.
     *
     * "No exception thrown" is not "decoded correctly" — a subtly wrong decode would simply
     * find no faces, which on the glasses is indistinguishable from a bad camera frame or a
     * face out of view. The reference figures come from the same image through OpenCV's
     * FaceDetectorYN, so a match here pins the whole Kotlin path end to end.
     */
    fun selfTest(ctx: Context): String {
        if (!ensure(ctx)) return "load fail"
        return try {
            val bytes = ctx.assets.open("selftest_320x240.gray").use { it.readBytes() }
            val luma = GlassCamera.Luma(bytes, 320, 240, 320)
            val r = runOn(luma, Rect(0, 0, 320, 240), 0, 320, 240)
            if (r.isEmpty()) "SELFTEST FAIL: 0 faces"
            else {
                val (b, sc) = r.maxByOrNull { it.second }!!
                // Expected from the Python reference: cx .4388 cy .2321 w .1777 h .2130
                val ok = kotlin.math.abs(b.centerX() - 0.4388f) < 0.03f &&
                         kotlin.math.abs(b.centerY() - 0.2321f) < 0.03f &&
                         kotlin.math.abs(b.width() - 0.1777f) < 0.03f
                "SELFTEST %s s=%.2f cx=%.3f cy=%.3f w=%.3f".format(
                    if (ok) "OK" else "MISMATCH", sc, b.centerX(), b.centerY(), b.width())
            }
        } catch (t: Throwable) { "SELFTEST THREW ${t.javaClass.simpleName}" }
    }

    /**
     * @param rotation degrees the buffer must be turned to make faces upright. Folded into the
     *   sampling loop rather than materialising a rotated copy of the frame.
     * @return boxes normalised to the FULL frame (0..1, origin top-left).
     */
    /**
     * @param crop region of the UPRIGHT image, in upright pixels.
     * @return boxes normalised to the UPRIGHT frame.
     *
     * Everything stays in upright (display-aligned) space. The previous version decoded, then
     * rotated boxes BACK into camera-buffer space, where the caller promptly treated them as if
     * buffer and display shared an orientation. With a 270 degree difference between them that
     * silently rotated every marker a quarter turn — which is what "detected, but noticeably
     * offset" was, and the mis-oriented crop that came with it is what made so much of the frame
     * read as out of view.
     */
    fun detect(ctx: Context, luma: GlassCamera.Luma, crop: Rect, rotation: Int,
               uW: Int, uH: Int): List<RectF> {
        if (!ensure(ctx)) return emptyList()
        prepMs = 0; runMs = 0
        val t0 = android.os.SystemClock.elapsedRealtime()
        val out = ArrayList<Pair<RectF, Float>>()
        // Two passes cover different distances (measured: the whole frame loses a 12 px face,
        // the upscaled crop finds it; the crop loses a 60 px face that overflows it). When
        // latency matters more than range, cropOnly keeps the far-field half, which is the half
        // this project actually needs.
        if (!cropOnly) out += runOn(luma, Rect(0, 0, uW, uH), rotation, uW, uH)
        out += runOn(luma, crop, rotation, uW, uH)
        lastMs = android.os.SystemClock.elapsedRealtime() - t0
        return nms(out)
    }

    private fun runOn(luma: GlassCamera.Luma, region: Rect, rotation: Int,
                      uW: Int, uH: Int): List<Pair<RectF, Float>> {
        val s = session ?: return emptyList()
        val e = env ?: return emptyList()
        if (region.width() < 8 || region.height() < 8) return emptyList()
        return try {
            val t0 = android.os.SystemClock.elapsedRealtime()
            val buf = FloatBuffer.allocate(3 * NW * NH)
            val arr = buf.array()
            val plane = NW * NH
            // Region is in UPRIGHT pixels; normalise it there, then rotate each sample point
            // into the camera buffer. No aspect swap games: the region already describes the
            // image the way the display sees it.
            val rw = region.width().toFloat(); val rh = region.height().toFloat()

            // LETTERBOX, not stretch. Fitting a 640x360 frame — or a ~129x96 crop — onto a
            // square input by scaling each axis independently makes faces 1.8x taller than wide
            // in one case and worse in the other. A face detector is trained on natural
            // proportions, so that distortion attacks the exact structure it matches on. Scale
            // uniformly, centre, and pad the rest with zeros.
            val k = minOf(NW / rw, NH / rh)
            val dw = rw * k; val dh = rh * k
            val offX = (NW - dw) / 2f; val offY = (NH - dh) / 2f
            lastBox = floatArrayOf(offX, offY, dw, dh)

            val rm = rotMap(rotation)
            java.util.Arrays.fill(arr, 0f)          // the pad
            // Every rotation here is a multiple of 90, so the source mapping is SEPARABLE: the
            // source x depends on only one of the output axes and the source y on the other.
            // Precomputing two tables turns the inner loop into table lookups plus the bilinear
            // blend, instead of recomputing an affine map per pixel.
            val yStart = offY.toInt().coerceAtLeast(0)
            val yEnd = (offY + dh).toInt().coerceAtMost(NH)
            val xStart = offX.toInt().coerceAtLeast(0)
            val xEnd = (offX + dw).toInt().coerceAtMost(NW)
            for (y in yStart until yEnd) {
                val v = (y - offY) / dh
                for (x in xStart until xEnd) {
                    val u = (x - offX) / dw
                    // Rotation resolved once into an affine map: the previous version branched
                    // and allocated a Pair for every one of 1.2 M pixels, which on a low-power
                    // core was a large share of the time being blamed on the model.
                    // (u,v) within the region -> upright-normalised -> buffer-normalised.
                    val gu = (region.left + u * rw) / uW
                    val gv = (region.top + v * rh) / uH
                    val su = rm.a11 * gu + rm.a12 * gv + rm.ox
                    val sv = rm.a21 * gu + rm.a22 * gv + rm.oy
                    // Bilinear: the crop is upscaled about 5x and nearest neighbour there gives
                    // blocky edges that measurably hurt a CNN. "It resamples anyway" only holds
                    // when DOWNsampling.
                    val fx = (su * luma.w).coerceIn(0f, luma.w - 1.001f)
                    val fy = (sv * luma.h).coerceIn(0f, luma.h - 1.001f)
                    val x0 = fx.toInt(); val y0 = fy.toInt()
                    val tx = fx - x0; val ty = fy - y0
                    val i00 = y0 * luma.rowStride + x0
                    val i10 = i00 + luma.rowStride
                    if (i10 + 1 >= luma.y.size) continue
                    val p00 = (luma.y[i00].toInt() and 0xFF).toFloat()
                    val p10 = (luma.y[i00 + 1].toInt() and 0xFF).toFloat()
                    val p01 = (luma.y[i10].toInt() and 0xFF).toFloat()
                    val p11 = (luma.y[i10 + 1].toInt() and 0xFF).toFloat()
                    val g = (p00 * (1 - tx) + p10 * tx) * (1 - ty) + (p01 * (1 - tx) + p11 * tx) * ty
                    val p = y * NW + x
                    arr[p] = g; arr[plane + p] = g; arr[2 * plane + p] = g
                }
            }
            prepMs += android.os.SystemClock.elapsedRealtime() - t0
            val t1 = android.os.SystemClock.elapsedRealtime()
            val tensor = OnnxTensor.createTensor(e, buf, longArrayOf(1, 3, NH.toLong(), NW.toLong()))
            val res = s.run(mapOf(s.inputNames.first() to tensor))
            runMs += android.os.SystemClock.elapsedRealtime() - t1
            val got = HashMap<String, Array<FloatArray>>()
            res.forEach { got[it.key] = flatten(it.value.value) }
            val dets = decode(got)
            res.close(); tensor.close()
            // Region-relative -> full-frame normalised, with the rotation undone.
            val lb = lastBox
            dets.map { (r, sc) ->
                // Undo the letterbox, then place inside the region — all in upright space.
                val a = RectF((r.left * NW - lb[0]) / lb[2], (r.top * NH - lb[1]) / lb[3],
                              (r.right * NW - lb[0]) / lb[2], (r.bottom * NH - lb[1]) / lb[3])
                RectF(
                    (region.left + a.left * rw) / uW, (region.top + a.top * rh) / uH,
                    (region.left + a.right * rw) / uW, (region.top + a.bottom * rh) / uH) to sc
            }
        } catch (t: Throwable) {
            lastError = "${t.javaClass.simpleName}: ${t.message}"
            Breadcrumb.add("yunet run FAIL $lastError")
            emptyList()
        }
    }

    private data class Rot(val a11: Float, val a12: Float, val a21: Float, val a22: Float,
                           val ox: Float, val oy: Float)

    /** (u,v) in upright space -> (su,sv) in source space, as an affine map. */
    private fun rotMap(rotation: Int): Rot = when (rotation) {
        90  -> Rot(0f, 1f, -1f, 0f, 0f, 1f)
        180 -> Rot(-1f, 0f, 0f, -1f, 1f, 1f)
        270 -> Rot(0f, -1f, 1f, 0f, 1f, 0f)
        else -> Rot(1f, 0f, 0f, 1f, 0f, 0f)
    }

    /** ORT hands back [1][N][C] here, not [N][C] — the batch axis is kept. The Python check
     *  used reshape(-1) and so never saw the rank, which is why this only surfaced on device.
     *  Accept either: a FloatArray element means 2-D, a nested Array means 3-D. */
    @Suppress("UNCHECKED_CAST")
    private fun flatten(v: Any?): Array<FloatArray> = when {
        v is Array<*> && v.firstOrNull() is Array<*> -> v[0] as Array<FloatArray>
        v is Array<*> -> v as Array<FloatArray>
        else -> arrayOf(floatArrayOf())
    }

    /** Decode, matching OpenCV's FaceDetectorYN. Boxes normalised to the model input. */
    private fun decode(o: Map<String, Array<FloatArray>>): List<Pair<RectF, Float>> {
        val out = ArrayList<Pair<RectF, Float>>()
        for (stride in intArrayOf(8, 16, 32)) {
            val cls = o["cls_$stride"] ?: continue
            val obj = o["obj_$stride"] ?: continue
            val bb = o["bbox_$stride"] ?: continue
            val cols = NW / stride
            for (i in cls.indices) {
                val c = cls[i].getOrElse(0) { 0f }
                val ob = obj[i].getOrElse(0) { 0f }
                val score = kotlin.math.sqrt(maxOf(c, 0f) * maxOf(ob, 0f))
                if (score < SCORE_THR) continue
                val b = bb.getOrNull(i) ?: continue
                val col = i % cols; val row = i / cols
                val cx = (col + b[0]) * stride / NW
                val cy = (row + b[1]) * stride / NH
                val w = kotlin.math.exp(b[2]) * stride / NW
                val h = kotlin.math.exp(b[3]) * stride / NH
                out.add(RectF(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2) to score)
            }
        }
        return out
    }

    private fun nms(dets: List<Pair<RectF, Float>>): List<RectF> {
        val sorted = dets.sortedByDescending { it.second }
        val keep = ArrayList<RectF>()
        for ((r, _) in sorted) {
            if (keep.none { iou(it, r) > NMS_IOU }) keep.add(r)
        }
        return keep
    }

    private fun iou(a: RectF, b: RectF): Float {
        val x0 = maxOf(a.left, b.left); val y0 = maxOf(a.top, b.top)
        val x1 = minOf(a.right, b.right); val y1 = minOf(a.bottom, b.bottom)
        val inter = maxOf(0f, x1 - x0) * maxOf(0f, y1 - y0)
        val ua = a.width() * a.height() + b.width() * b.height() - inter
        return if (ua <= 0f) 0f else inter / ua
    }
}
