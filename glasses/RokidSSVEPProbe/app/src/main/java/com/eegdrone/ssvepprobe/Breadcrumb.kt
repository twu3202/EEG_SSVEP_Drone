package com.eegdrone.ssvepprobe

import android.content.Context
import java.io.File

/**
 * A crash- and restart-surviving log, shown on the glasses' own HUD.
 *
 * The probe is installed over CXR-L from a phone, so there is no adb and no logcat. When the
 * Activity restarted mid-capture the only evidence was the half-second sync flash reappearing
 * — everything explaining WHY had already gone with the process. Logging to a file in internal
 * storage and painting the tail of it on screen turns the glasses into a device that can report
 * its own failures with nothing plugged in.
 *
 * Deliberately tiny and synchronous: a debugging aid that needs its own debugging is useless,
 * and losing the last line before a crash is exactly the line that matters.
 */
object Breadcrumb {

    private const val FILE = "breadcrumb.txt"
    private const val KEEP = 40

    private var dir: File? = null
    private var t0 = 0L

    fun init(ctx: Context) {
        dir = ctx.filesDir
        t0 = android.os.SystemClock.elapsedRealtime()
        // Any uncaught throw — including on the camera's background thread — is written before
        // the process dies, so the next launch can show what killed the previous one.
        val prev = Thread.getDefaultUncaughtExceptionHandler()
        Thread.setDefaultUncaughtExceptionHandler { th, e ->
            add("CRASH ${th.name}: ${e.javaClass.simpleName}: ${e.message}")
            e.stackTrace.take(3).forEach { add("  at ${it.className.substringAfterLast('.')}.${it.methodName}:${it.lineNumber}") }
            prev?.uncaughtException(th, e)
        }
    }

    @Synchronized
    fun add(line: String) {
        val d = dir ?: return
        val t = (android.os.SystemClock.elapsedRealtime() - t0) / 1000.0
        try {
            val f = File(d, FILE)
            val old = if (f.exists()) f.readLines() else emptyList()
            val next = (old + "%6.2f %s".format(t, line)).takeLast(KEEP)
            f.writeText(next.joinToString("\n"))
        } catch (_: Exception) { }
        android.util.Log.i("SSVEPProbe", line)
    }

    fun tail(n: Int): List<String> {
        val d = dir ?: return emptyList()
        return try { File(d, FILE).readLines().takeLast(n) } catch (_: Exception) { emptyList() }
    }

    fun clear() { val d = dir ?: return; try { File(d, FILE).delete() } catch (_: Exception) {} }
}
