package com.rayankurd.faceswap

import android.content.ContentValues
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.Bundle
import android.os.Environment
import android.provider.MediaStore
import android.view.View
import android.view.WindowManager
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.ImageView
import android.widget.ProgressBar
import android.widget.Spinner
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import org.opencv.android.OpenCVLoader
import org.opencv.android.Utils
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgcodecs.Imgcodecs
import org.opencv.imgproc.Imgproc
import java.io.File

class MainActivity : AppCompatActivity() {

    private val MAX_SIDE = 1280

    private var faceBmp: Bitmap? = null
    private var targetBmp: Bitmap? = null        // photo, or preview frame when target is a video
    private var targetVideoUri: Uri? = null
    private var resultBmp: Bitmap? = null        // photo result, or preview frame of video result
    private var resultVideoUri: Uri? = null
    private var savedUri: Uri? = null
    @Volatile private var cancelFlag = false

    private lateinit var imgFace: ImageView
    private lateinit var imgTarget: ImageView
    private lateinit var imgResult: ImageView
    private lateinit var progress: ProgressBar
    private lateinit var txtStatus: TextView
    private lateinit var btnSwap: Button
    private lateinit var btnCancel: Button
    private lateinit var spinQuality: Spinner

    private val pickFace = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        uri?.let { faceBmp = loadBitmap(it); imgFace.setImageBitmap(faceBmp) }
    }
    private val pickTarget = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        uri?.let { onTargetPicked(it) }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        if (!OpenCVLoader.initLocal()) {
            Toast.makeText(this, "Could not load image engine", Toast.LENGTH_LONG).show()
        }

        imgFace = findViewById(R.id.imgFace)
        imgTarget = findViewById(R.id.imgTarget)
        imgResult = findViewById(R.id.imgResult)
        progress = findViewById(R.id.progress)
        txtStatus = findViewById(R.id.txtStatus)
        btnSwap = findViewById(R.id.btnSwap)
        btnCancel = findViewById(R.id.btnCancel)
        spinQuality = findViewById(R.id.spinQuality)
        spinQuality.adapter = ArrayAdapter(
            this, android.R.layout.simple_spinner_dropdown_item,
            VideoSwapper.qualities.map { it.label }
        )
        spinQuality.setSelection(1)

        findViewById<Button>(R.id.btnFace).setOnClickListener { pickFace.launch(arrayOf("image/*")) }
        findViewById<Button>(R.id.btnTarget).setOnClickListener { pickTarget.launch(arrayOf("image/*", "video/*")) }
        findViewById<Button>(R.id.btnReverse).setOnClickListener {
            if (targetVideoUri != null) {
                Toast.makeText(this, "Switching works only when both are photos.", Toast.LENGTH_SHORT).show()
            } else {
                val tmp = faceBmp; faceBmp = targetBmp; targetBmp = tmp
                imgFace.setImageBitmap(faceBmp); imgTarget.setImageBitmap(targetBmp)
            }
        }
        btnSwap.setOnClickListener { doSwap() }
        btnCancel.setOnClickListener { cancelFlag = true; txtStatus.text = "Cancelling..." }
        imgResult.setOnClickListener {
            resultVideoUri?.let {
                startActivity(Intent(Intent.ACTION_VIEW).setDataAndType(it, "video/mp4")
                    .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION))
            }
        }
        findViewById<Button>(R.id.btnSave).setOnClickListener {
            if (saveResult() != null) Toast.makeText(this, "Saved to Pictures/FaceSwap or Movies/FaceSwap", Toast.LENGTH_SHORT).show()
        }
        findViewById<Button>(R.id.btnShare).setOnClickListener {
            val uri = saveResult() ?: return@setOnClickListener
            val send = Intent(Intent.ACTION_SEND).apply {
                type = if (resultVideoUri != null) "video/mp4" else "image/png"
                putExtra(Intent.EXTRA_STREAM, uri)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            startActivity(Intent.createChooser(send, "Share"))
        }
    }

    // ---------------- picking ----------------

    private fun onTargetPicked(uri: Uri) {
        val mime = contentResolver.getType(uri) ?: ""
        if (mime.startsWith("video/")) {
            targetVideoUri = uri
            targetBmp = videoFrame(uri)
            imgTarget.setImageBitmap(targetBmp)
            txtStatus.text = "Video selected. Longer videos take longer."
        } else {
            targetVideoUri = null
            targetBmp = loadBitmap(uri)
            imgTarget.setImageBitmap(targetBmp)
        }
    }

    private fun videoFrame(uri: Uri): Bitmap? = try {
        val r = MediaMetadataRetriever()
        r.setDataSource(this, uri)
        val f = r.getFrameAtTime(0)
        r.release()
        f
    } catch (e: Exception) { null }

    // ---------------- swapping ----------------

    private fun doSwap() {
        val face = faceBmp
        if (face == null || targetBmp == null) {
            txtStatus.text = "Pick both files first."
            return
        }
        val vUri = targetVideoUri
        if (vUri != null) swapVideo(face, vUri) else swapPhoto(face, targetBmp!!)
    }

    private fun setBusy(busy: Boolean, video: Boolean = false) {
        progress.visibility = if (busy) View.VISIBLE else View.GONE
        btnSwap.isEnabled = !busy
        btnCancel.visibility = if (busy && video) View.VISIBLE else View.GONE
        if (busy) window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        else window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
    }

    private fun swapPhoto(face: Bitmap, target: Bitmap) {
        setBusy(true)
        txtStatus.text = "Working..."
        Thread {
            var message = "Done!"
            var result: Bitmap? = null
            var prepared: FaceSwapper.Prepared? = null
            try {
                prepared = FaceSwapper.prepare(face)
                val tp = FaceSwapper.landmarks(target)
                if (prepared == null) message = "No face found in photo 1."
                else if (tp == null) message = "No face found in photo 2."
                else if (prepared.pts.size != tp.size) message = "Could not match the faces. Try clearer photos."
                else result = FaceSwapper.swap(prepared, target, tp)
            } catch (e: Throwable) {
                message = "Error: ${e.message}"
            } finally {
                prepared?.release()
            }
            runOnUiThread {
                setBusy(false)
                txtStatus.text = message
                if (result != null) {
                    resultBmp = result
                    resultVideoUri = null
                    savedUri = null
                    imgResult.setImageBitmap(result)
                }
            }
        }.start()
    }

    private fun swapVideo(face: Bitmap, vUri: Uri) {
        val q = VideoSwapper.qualities[spinQuality.selectedItemPosition]
        cancelFlag = false
        setBusy(true, video = true)
        txtStatus.text = "Starting video... keep the app open."
        Thread {
            var message = "Done! Tap the result to play it."
            var saved: Uri? = null
            var thumb: Bitmap? = null
            val outFile = File(cacheDir, "swap_${System.currentTimeMillis()}.mp4")
            var prepared: FaceSwapper.Prepared? = null
            try {
                prepared = FaceSwapper.prepare(face)
                if (prepared == null) {
                    message = "No face found in photo 1."
                } else {
                    val ok = VideoSwapper.process(
                        this, vUri, prepared, q, outFile,
                        { d, t -> runOnUiThread { txtStatus.text = "Frame $d / $t" } },
                        { cancelFlag }
                    )
                    if (!ok) message = "Cancelled."
                    else {
                        saved = saveVideoFile(outFile)
                        if (saved == null) message = "Could not save the video."
                        else {
                            thumb = videoFrame(saved)
                            message = if (!VideoSwapper.lastHadAudio) "Done! (This video has no sound.) Tap the result to play it."
                            else if (VideoSwapper.lastAudioKept) "Done! Sound kept. Tap the result to play it."
                            else "Done, but the sound could not be kept."
                        }
                    }
                }
            } catch (e: Throwable) {
                message = "Error: ${e.message}"
            } finally {
                prepared?.release()
                outFile.delete()
            }
            runOnUiThread {
                setBusy(false)
                txtStatus.text = message
                if (saved != null) {
                    resultVideoUri = saved
                    savedUri = saved
                    resultBmp = thumb
                    imgResult.setImageBitmap(thumb)
                }
            }
        }.start()
    }

    // ---------------- saving ----------------

    private fun saveVideoFile(file: File): Uri? {
        val values = ContentValues().apply {
            put(MediaStore.Video.Media.DISPLAY_NAME, "faceswap_${System.currentTimeMillis()}.mp4")
            put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
            put(MediaStore.Video.Media.RELATIVE_PATH, Environment.DIRECTORY_MOVIES + "/FaceSwap")
        }
        val uri = contentResolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values) ?: return null
        contentResolver.openOutputStream(uri)?.use { o -> file.inputStream().use { it.copyTo(o) } }
        return uri
    }

    private fun saveResult(): Uri? {
        savedUri?.let { return it }
        val bmp = resultBmp
        if (bmp == null) {
            Toast.makeText(this, "Nothing to save yet.", Toast.LENGTH_SHORT).show()
            return null
        }
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, "faceswap_${System.currentTimeMillis()}.png")
            put(MediaStore.Images.Media.MIME_TYPE, "image/png")
            put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/FaceSwap")
        }
        val uri = contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
        if (uri == null) {
            Toast.makeText(this, "Could not save.", Toast.LENGTH_SHORT).show()
            return null
        }
        contentResolver.openOutputStream(uri)?.use { bmp.compress(Bitmap.CompressFormat.PNG, 100, it) }
        savedUri = uri
        return uri
    }

    // ---------------- loading any photo format ----------------

    /**
     * 1) Android ImageDecoder: JPEG, PNG, WebP, GIF, BMP, ICO, HEIC/HEIF, AVIF (Android 12+), DNG
     * 2) OpenCV fallback: also TIFF, PPM/PGM, SR, HDR and other less common formats
     */
    private fun loadBitmap(uri: Uri): Bitmap? {
        try {
            val src = ImageDecoder.createSource(contentResolver, uri)
            val bmp = ImageDecoder.decodeBitmap(src) { decoder, info, _ ->
                decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                val longSide = maxOf(info.size.width, info.size.height)
                if (longSide > MAX_SIDE) {
                    val s = MAX_SIDE.toFloat() / longSide
                    decoder.setTargetSize(
                        (info.size.width * s).toInt().coerceAtLeast(1),
                        (info.size.height * s).toInt().coerceAtLeast(1)
                    )
                }
            }
            return if (bmp.config == Bitmap.Config.ARGB_8888) bmp else bmp.copy(Bitmap.Config.ARGB_8888, false)
        } catch (_: Throwable) { }

        try {
            val bytes = contentResolver.openInputStream(uri)?.use { it.readBytes() } ?: return null
            val buf = Mat(1, bytes.size, CvType.CV_8UC1)
            buf.put(0, 0, bytes)
            var mat = Imgcodecs.imdecode(buf, Imgcodecs.IMREAD_COLOR)
            if (mat.empty()) throw IllegalStateException("unsupported")
            val longSide = maxOf(mat.cols(), mat.rows())
            if (longSide > MAX_SIDE) {
                val s = MAX_SIDE.toDouble() / longSide
                val small = Mat()
                Imgproc.resize(mat, small, Size(mat.cols() * s, mat.rows() * s))
                mat = small
            }
            Imgproc.cvtColor(mat, mat, Imgproc.COLOR_BGR2RGBA)
            val bmp = Bitmap.createBitmap(mat.cols(), mat.rows(), Bitmap.Config.ARGB_8888)
            Utils.matToBitmap(mat, bmp)
            return bmp
        } catch (e: Throwable) {
            Toast.makeText(this, "This photo format is not supported on this phone.", Toast.LENGTH_LONG).show()
            return null
        }
    }
}
