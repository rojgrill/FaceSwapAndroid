package com.rayankurd.faceswap

import android.graphics.Bitmap
import android.graphics.PointF
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetectorOptions
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfFloat6
import org.opencv.core.MatOfInt
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import org.opencv.imgproc.Subdiv2D
import org.opencv.photo.Photo
import kotlin.math.max
import kotlin.math.roundToInt

object FaceSwapper {

    /** The face we paste: image + landmarks, prepared once (important for video). */
    class Prepared(val rgb: Mat, val pts: List<PointF>) {
        fun release() = rgb.release()
    }

    private val detector by lazy {
        FaceDetection.getClient(
            FaceDetectorOptions.Builder()
                .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
                .setContourMode(FaceDetectorOptions.CONTOUR_MODE_ALL)
                .build()
        )
    }

    private fun argb(bmp: Bitmap): Bitmap =
        if (bmp.config == Bitmap.Config.ARGB_8888) bmp else bmp.copy(Bitmap.Config.ARGB_8888, false)

    /** Contour points of the biggest face, or null if none. Call off the main thread. */
    fun landmarks(bmp: Bitmap): List<PointF>? {
        val faces = Tasks.await(detector.process(InputImage.fromBitmap(argb(bmp), 0)))
        val face = faces.maxByOrNull { it.boundingBox.width() * it.boundingBox.height() } ?: return null
        val pts = face.allContours.flatMap { it.points }
        return if (pts.size < 50) null else pts
    }

    fun prepare(face: Bitmap): Prepared? {
        val pts = landmarks(face) ?: return null
        return Prepared(toRgb(face), pts.map { clamp(it, face.width, face.height) })
    }

    private fun toRgb(bmp: Bitmap): Mat {
        val m = Mat()
        Utils.bitmapToMat(argb(bmp), m)
        Imgproc.cvtColor(m, m, Imgproc.COLOR_RGBA2RGB)
        return m
    }

    private fun clamp(p: PointF, w: Int, h: Int) =
        PointF(p.x.coerceIn(1f, w - 2f), p.y.coerceIn(1f, h - 2f))

    private fun pt(p: PointF) = Point(p.x.toDouble(), p.y.toDouble())

    /** Puts the prepared face onto the face found in [target]. */
    fun swap(src: Prepared, target: Bitmap, targetPts: List<PointF>): Bitmap {
        val srcRgb = src.rgb
        val dstRgb = toRgb(target)
        val sp = src.pts
        val dp = targetPts.map { clamp(it, target.width, target.height) }

        val subdiv = Subdiv2D(Rect(0, 0, target.width, target.height))
        for (p in dp) subdiv.insert(pt(p))
        val tl = MatOfFloat6()
        subdiv.getTriangleList(tl)
        val t = tl.toArray()

        val index = HashMap<Pair<Int, Int>, Int>()
        dp.forEachIndexed { i, p -> index.putIfAbsent(Pair(p.x.roundToInt(), p.y.roundToInt()), i) }

        val warped = dstRgb.clone()
        var n = 0
        while (n + 5 < t.size) {
            val ids = IntArray(3) { k ->
                index[Pair(t[n + k * 2].roundToInt(), t[n + k * 2 + 1].roundToInt())] ?: -1
            }
            n += 6
            if (ids.any { it < 0 } || ids.distinct().size < 3) continue

            val s = ids.map { pt(sp[it]) }
            val d = ids.map { pt(dp[it]) }
            val r1 = Imgproc.boundingRect(MatOfPoint(*s.toTypedArray()))
            val r2 = Imgproc.boundingRect(MatOfPoint(*d.toTypedArray()))
            if (r1.width < 1 || r1.height < 1 || r2.width < 1 || r2.height < 1) continue

            val sLocal = MatOfPoint2f(*s.map { Point(it.x - r1.x, it.y - r1.y) }.toTypedArray())
            val dLocal = MatOfPoint2f(*d.map { Point(it.x - r2.x, it.y - r2.y) }.toTypedArray())
            val m = Imgproc.getAffineTransform(sLocal, dLocal)
            val crop = Mat(srcRgb, r1)
            val patch = Mat()
            Imgproc.warpAffine(
                crop, patch, m, Size(r2.width.toDouble(), r2.height.toDouble()),
                Imgproc.INTER_LINEAR, Core.BORDER_REFLECT_101
            )
            val triMask = Mat.zeros(r2.height, r2.width, CvType.CV_8UC1)
            Imgproc.fillConvexPoly(triMask, MatOfPoint(*dLocal.toArray()), Scalar(255.0))
            patch.copyTo(Mat(warped, r2), triMask)
            m.release(); crop.release(); patch.release(); triMask.release()
        }

        val all = MatOfPoint(*dp.map { pt(it) }.toTypedArray())
        val hullIdx = MatOfInt()
        Imgproc.convexHull(all, hullIdx)
        val allArr = all.toArray()
        val hull = hullIdx.toArray().map { allArr[it] }.toTypedArray()
        val hullMat = MatOfPoint(*hull)
        val mask = Mat.zeros(dstRgb.size(), CvType.CV_8UC1)
        Imgproc.fillConvexPoly(mask, hullMat, Scalar(255.0))
        val box = Imgproc.boundingRect(hullMat)
        var k = max(3, box.width / 25)
        if (k % 2 == 0) k++
        Imgproc.erode(mask, mask, Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(k.toDouble(), k.toDouble())))

        val out = Mat()
        val center = Point(box.x + box.width / 2.0, box.y + box.height / 2.0)
        try {
            Photo.seamlessClone(warped, dstRgb, mask, center, out, Photo.NORMAL_CLONE)
        } catch (e: Exception) {
            warped.copyTo(dstRgb, mask)
            dstRgb.copyTo(out)
        }

        val rgba = Mat()
        Imgproc.cvtColor(out, rgba, Imgproc.COLOR_RGB2RGBA)
        val result = Bitmap.createBitmap(out.cols(), out.rows(), Bitmap.Config.ARGB_8888)
        Utils.matToBitmap(rgba, result)
        listOf(dstRgb, warped, mask, out, rgba).forEach { it.release() }
        return result
    }
}
