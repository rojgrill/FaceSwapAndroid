package com.rayankurd.faceswap

import android.content.Context
import android.graphics.Bitmap
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMetadataRetriever
import android.media.MediaMuxer
import android.net.Uri
import org.opencv.android.Utils
import org.opencv.core.Mat
import org.opencv.imgproc.Imgproc
import java.io.File
import java.nio.ByteBuffer
import kotlin.math.max
import kotlin.math.min

/**
 * Swaps the face in any video the phone can decode (MP4, MOV, MKV, WebM, 3GP, HEVC, ...).
 * Output is always H.264 MP4 (plays everywhere). Audio is kept when possible.
 */
object VideoSwapper {

    class Quality(val label: String, val maxSide: Int, val fps: Int)

    @Volatile var lastHadAudio = false
    @Volatile var lastAudioKept = false

    private fun findAudio(ax: MediaExtractor): Int {
        for (i in 0 until ax.trackCount) {
            if (ax.getTrackFormat(i).getString(MediaFormat.KEY_MIME)?.startsWith("audio/") == true) return i
        }
        return -1
    }

    val qualities = listOf(
        Quality("Fast (360p, 10 fps)", 640, 10),
        Quality("Normal (540p, 15 fps)", 960, 15),
        Quality("High (720p, 24 fps)", 1280, 24)
    )

    /** Returns true when finished, false when cancelled. */
    fun process(
        ctx: Context, uri: Uri, face: FaceSwapper.Prepared, q: Quality, out: File,
        onProgress: (Int, Int) -> Unit, cancelled: () -> Boolean
    ): Boolean {
        val mmr = MediaMetadataRetriever()
        mmr.setDataSource(ctx, uri)
        val durMs = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLong() ?: 0L
        var vw = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH)?.toInt() ?: 0
        var vh = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT)?.toInt() ?: 0
        val rot = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION)?.toInt() ?: 0
        if (vw == 0 || vh == 0 || durMs == 0L) {
            mmr.release()
            throw IllegalStateException("This video cannot be read on this phone.")
        }
        if (rot == 90 || rot == 270) { val t = vw; vw = vh; vh = t }

        val scale = min(1f, q.maxSide / max(vw, vh).toFloat())
        val w = max(16, (vw * scale).toInt() / 16 * 16)
        val h = max(16, (vh * scale).toInt() / 16 * 16)
        val fps = q.fps
        val total = max(1, (durMs * fps / 1000).toInt())

        // Audio: AAC is copied as-is; every other format is converted to AAC first, so the sound is kept
        var ax = MediaExtractor()
        ax.setDataSource(ctx, uri, null)
        var audioIdx = findAudio(ax)
        lastHadAudio = audioIdx >= 0
        lastAudioKept = false
        var audioTmp: File? = null
        if (audioIdx >= 0 &&
            ax.getTrackFormat(audioIdx).getString(MediaFormat.KEY_MIME) != MediaFormat.MIMETYPE_AUDIO_AAC
        ) {
            ax.release()
            val f = File(ctx.cacheDir, "audio_${System.nanoTime()}.m4a")
            val ok = try { AudioTranscoder.toAac(ctx, uri, audioIdx, f, cancelled) } catch (e: Exception) { false }
            ax = MediaExtractor()
            if (ok) {
                ax.setDataSource(f.absolutePath)
                audioTmp = f
                audioIdx = findAudio(ax)
            } else {
                f.delete()
                ax.setDataSource(ctx, uri, null)
                audioIdx = -1
            }
        }
        if (audioIdx >= 0) ax.selectTrack(audioIdx)

        val format = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, w, h).apply {
            setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible)
            setInteger(MediaFormat.KEY_BIT_RATE, (w * h * fps * 0.12).toInt().coerceIn(500_000, 12_000_000))
            setInteger(MediaFormat.KEY_FRAME_RATE, fps)
            setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
        }
        val enc = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
        enc.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
        enc.start()
        val muxer = MediaMuxer(out.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)

        var vTrack = -1
        var aTrack = -1
        var started = false
        var eos = false
        val info = MediaCodec.BufferInfo()

        fun drain(wait: Boolean) {
            while (!eos) {
                val idx = enc.dequeueOutputBuffer(info, if (wait) 10_000 else 0)
                if (idx == MediaCodec.INFO_TRY_AGAIN_LATER) { if (wait) continue else return }
                if (idx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                    vTrack = muxer.addTrack(enc.outputFormat)
                    if (audioIdx >= 0) {
                        aTrack = try { muxer.addTrack(ax.getTrackFormat(audioIdx)) } catch (e: Exception) { -1 }
                    }
                    muxer.start(); started = true
                    continue
                }
                if (idx < 0) continue
                val buf = enc.getOutputBuffer(idx)!!
                if (info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG != 0) info.size = 0
                if (info.size > 0 && started) {
                    buf.position(info.offset)
                    buf.limit(info.offset + info.size)
                    muxer.writeSampleData(vTrack, buf, info)
                }
                enc.releaseOutputBuffer(idx, false)
                if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) eos = true
            }
        }

        fun nextInput(): Int {
            var i = -1
            while (i < 0) {
                i = enc.dequeueInputBuffer(10_000)
                if (i < 0) drain(false)
            }
            return i
        }

        val yuvBytes = ByteArray(w * h * 3 / 2)
        fun feed(bmp: Bitmap, tUs: Long) {
            val rgba = Mat()
            Utils.bitmapToMat(bmp, rgba)
            val yuv = Mat()
            Imgproc.cvtColor(rgba, yuv, Imgproc.COLOR_RGBA2YUV_I420)
            yuv.get(0, 0, yuvBytes)
            rgba.release(); yuv.release()

            val inIdx = nextInput()
            val img = enc.getInputImage(inIdx)!!
            val planes = img.planes
            fun fill(p: android.media.Image.Plane, off: Int, pw: Int, ph: Int) {
                val b = p.buffer
                val rs = p.rowStride
                val ps = p.pixelStride
                for (r in 0 until ph) {
                    if (ps == 1) {
                        b.position(r * rs)
                        b.put(yuvBytes, off + r * pw, pw)
                    } else {
                        for (c in 0 until pw) b.put(r * rs + c * ps, yuvBytes[off + r * pw + c])
                    }
                }
            }
            fill(planes[0], 0, w, h)
            fill(planes[1], w * h, w / 2, h / 2)
            fill(planes[2], w * h * 5 / 4, w / 2, h / 2)
            enc.queueInputBuffer(inIdx, 0, w * h * 3 / 2, tUs, 0)
        }

        var finished = false
        try {
            var last: Bitmap? = null
            var lastUs = 0L
            for (i in 0 until total) {
                if (cancelled()) return false
                val tUs = i * 1_000_000L / fps
                var frame = mmr.getScaledFrameAtTime(tUs, MediaMetadataRetriever.OPTION_CLOSEST, w, h)
                    ?: last ?: continue
                if (frame.width != w || frame.height != h) frame = Bitmap.createScaledBitmap(frame, w, h, true)
                last = frame

                val result = try {
                    val tp = FaceSwapper.landmarks(frame)
                    if (tp != null && tp.size == face.pts.size) FaceSwapper.swap(face, frame, tp) else frame
                } catch (e: Exception) {
                    frame
                }
                feed(result, tUs)
                lastUs = tUs
                onProgress(i + 1, total)
                drain(false)
            }

            val eosIdx = nextInput()
            enc.queueInputBuffer(eosIdx, 0, 0, lastUs + 1_000_000L / fps, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
            drain(true)

            if (aTrack >= 0) {
                val buf = ByteBuffer.allocate(1 shl 20)
                val ai = MediaCodec.BufferInfo()
                while (true) {
                    val n = ax.readSampleData(buf, 0)
                    if (n < 0) break
                    ai.set(0, n, ax.sampleTime, ax.sampleFlags)
                    muxer.writeSampleData(aTrack, buf, ai)
                    ax.advance()
                }
            }
            lastAudioKept = aTrack >= 0
            finished = true
            return true
        } finally {
            try { enc.stop() } catch (_: Exception) {}
            try { enc.release() } catch (_: Exception) {}
            try { if (started) muxer.stop() } catch (_: Exception) {}
            try { muxer.release() } catch (_: Exception) {}
            try { mmr.release() } catch (_: Exception) {}
            try { ax.release() } catch (_: Exception) {}
            audioTmp?.delete()
            if (!finished) out.delete()
        }
    }
}
