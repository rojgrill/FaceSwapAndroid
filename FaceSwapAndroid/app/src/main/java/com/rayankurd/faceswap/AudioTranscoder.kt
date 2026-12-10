package com.rayankurd.faceswap

import android.content.Context
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMuxer
import android.net.Uri
import java.io.File
import java.nio.ByteBuffer
import kotlin.math.min

/** Converts the sound of any video (opus, vorbis, mp3, ac3, flac, amr...) to AAC in an .m4a file. */
object AudioTranscoder {

    fun toAac(ctx: Context, uri: Uri, trackIdx: Int, out: File, cancelled: () -> Boolean): Boolean {
        val ex = MediaExtractor()
        ex.setDataSource(ctx, uri, null)
        val inFmt = ex.getTrackFormat(trackIdx)
        val mime = inFmt.getString(MediaFormat.KEY_MIME)
        if (mime == null) { ex.release(); return false }
        ex.selectTrack(trackIdx)

        val dec = MediaCodec.createDecoderByType(mime)
        dec.configure(inFmt, null, null, 0)
        dec.start()
        val muxer = MediaMuxer(out.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)

        var enc: MediaCodec? = null
        var rate = 0
        var ch = 0
        var track = -1
        var muxStarted = false
        var encDone = false
        var wrote = false
        val dInfo = MediaCodec.BufferInfo()
        val eInfo = MediaCodec.BufferInfo()

        fun startEnc(fmt: MediaFormat) {
            rate = fmt.getInteger(MediaFormat.KEY_SAMPLE_RATE)
            ch = fmt.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
            val ef = MediaFormat.createAudioFormat(MediaFormat.MIMETYPE_AUDIO_AAC, rate, ch).apply {
                setInteger(MediaFormat.KEY_AAC_PROFILE, MediaCodecInfo.CodecProfileLevel.AACObjectLC)
                setInteger(MediaFormat.KEY_BIT_RATE, if (ch == 1) 96_000 else 128_000)
            }
            val e = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_AUDIO_AAC)
            e.configure(ef, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            e.start()
            enc = e
        }

        fun drainEnc() {
            val e = enc ?: return
            while (true) {
                val i = e.dequeueOutputBuffer(eInfo, 0)
                if (i == MediaCodec.INFO_TRY_AGAIN_LATER) return
                if (i == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                    track = muxer.addTrack(e.outputFormat)
                    muxer.start(); muxStarted = true
                    continue
                }
                if (i < 0) continue
                val b = e.getOutputBuffer(i)!!
                if (eInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG != 0) eInfo.size = 0
                if (eInfo.size > 0 && muxStarted) {
                    b.position(eInfo.offset)
                    b.limit(eInfo.offset + eInfo.size)
                    muxer.writeSampleData(track, b, eInfo)
                    wrote = true
                }
                e.releaseOutputBuffer(i, false)
                if (eInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) { encDone = true; return }
            }
        }

        fun pushPcm(buf: ByteBuffer, ptsUs: Long) {
            val e = enc!!
            val frame = 2 * ch
            var samples = 0L
            while (buf.hasRemaining()) {
                val i = e.dequeueInputBuffer(5000)
                if (i < 0) { drainEnc(); continue }
                val ib = e.getInputBuffer(i)!!
                ib.clear()
                var n = min(ib.remaining(), buf.remaining())
                n -= n % frame
                if (n <= 0) break
                val oldLimit = buf.limit()
                buf.limit(buf.position() + n)
                ib.put(buf)
                buf.limit(oldLimit)
                e.queueInputBuffer(i, 0, n, ptsUs + samples * 1_000_000L / rate, 0)
                samples += n / frame
            }
        }

        fun sendEos() {
            val e = enc ?: return
            while (true) {
                val i = e.dequeueInputBuffer(5000)
                if (i >= 0) { e.queueInputBuffer(i, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM); break }
                drainEnc()
            }
        }

        var inputDone = false
        var decDone = false
        try {
            while (!encDone) {
                if (cancelled()) return false
                if (!inputDone) {
                    val i = dec.dequeueInputBuffer(5000)
                    if (i >= 0) {
                        val n = ex.readSampleData(dec.getInputBuffer(i)!!, 0)
                        if (n < 0) {
                            dec.queueInputBuffer(i, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            inputDone = true
                        } else {
                            dec.queueInputBuffer(i, 0, n, ex.sampleTime, 0)
                            ex.advance()
                        }
                    }
                }
                if (!decDone) {
                    val o = dec.dequeueOutputBuffer(dInfo, 5000)
                    if (o == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                        if (enc == null) startEnc(dec.outputFormat)
                    } else if (o >= 0) {
                        if (enc == null) startEnc(dec.outputFormat)
                        val b = dec.getOutputBuffer(o)!!
                        if (dInfo.size > 0) {
                            b.position(dInfo.offset)
                            b.limit(dInfo.offset + dInfo.size)
                            pushPcm(b, dInfo.presentationTimeUs)
                        }
                        dec.releaseOutputBuffer(o, false)
                        if (dInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) {
                            decDone = true
                            if (enc == null) return false
                            sendEos()
                        }
                    }
                }
                drainEnc()
            }
            return wrote
        } finally {
            try { enc?.stop() } catch (_: Exception) {}
            try { enc?.release() } catch (_: Exception) {}
            try { dec.stop() } catch (_: Exception) {}
            try { dec.release() } catch (_: Exception) {}
            try { if (muxStarted) muxer.stop() } catch (_: Exception) {}
            try { muxer.release() } catch (_: Exception) {}
            try { ex.release() } catch (_: Exception) {}
            if (!wrote) out.delete()
        }
    }
}
