import 'dart:io';
import 'dart:math';
import 'dart:typed_data';

import 'package:camera/camera.dart';
import 'package:face_detection_tflite/face_detection_tflite.dart' as face_tflite;
import 'package:flutter/foundation.dart' show debugPrint, kIsWeb;
import 'package:flutter_litert/flutter_litert.dart' show CameraFrameRotation;
import 'package:image/image.dart' as img;

/// Threshold & consensus settings for ArcFace-only (128-d) verification.
///
/// NOTE: These defaults are conservative provisional values designed to keep
/// false accepts low. Calibrate them using `tool/evaluate_face_thresholds` on
/// your consented campus dataset rather than relying on uncalibrated guesses.
class FaceMatchConfig {
  final double verifiedThreshold;
  final double singleCandidateThreshold;
  final double ambiguousFloor;
  final double minMargin;
  final int requiredConsecutiveFrames;
  final double enrolmentDuplicateWarnThreshold;
  final double enrolmentMinIntraSimilarity;
  final bool calibratedOnDataset;
  final String? calibrationNotes;

  const FaceMatchConfig({
    this.verifiedThreshold = 0.83,
    this.singleCandidateThreshold = 0.87,
    this.ambiguousFloor = 0.48,
    this.minMargin = 0.10,
    this.requiredConsecutiveFrames = 3,
    this.enrolmentDuplicateWarnThreshold = 0.56,
    this.enrolmentMinIntraSimilarity = 0.72,
    this.calibratedOnDataset = false,
    this.calibrationNotes,
  });

  static const FaceMatchConfig productionDefault = FaceMatchConfig();

  FaceMatchConfig withThresholdOverride(double threshold) {
    final v = threshold.clamp(0.50, 0.95);
    final single = min(0.95, max(v + 0.04, v));
    final amb = min(v - 0.04, max(0.30, v - 0.16)).clamp(0.20, 0.85);
    return FaceMatchConfig(
      verifiedThreshold: v,
      singleCandidateThreshold: single,
      ambiguousFloor: amb,
      minMargin: minMargin,
      requiredConsecutiveFrames: requiredConsecutiveFrames,
      enrolmentDuplicateWarnThreshold: enrolmentDuplicateWarnThreshold,
      enrolmentMinIntraSimilarity: enrolmentMinIntraSimilarity,
      calibratedOnDataset: calibratedOnDataset,
      calibrationNotes: calibrationNotes,
    );
  }

  factory FaceMatchConfig.fromJson(Map<String, dynamic> json) {
    final calibrated = json['calibrated_on_dataset'] == true;
    final rawVerified =
        (json['verified_threshold'] as num?)?.toDouble() ?? 0.83;
    final verified = (!calibrated && rawVerified < 0.83) ? 0.83 : rawVerified;
    final rawSingle =
        (json['single_candidate_threshold'] as num?)?.toDouble() ??
            max(verified + 0.04, 0.87);
    final single = (!calibrated && rawSingle < max(verified + 0.04, 0.87))
        ? max(verified + 0.04, 0.87)
        : rawSingle;
    final ambiguous =
        (json['ambiguous_floor'] as num?)?.toDouble() ??
            max(0.30, verified - 0.16);
    final margin = (json['min_margin'] as num?)?.toDouble() ?? 0.10;
    final frames =
        (json['required_consecutive_frames'] as num?)?.toInt() ?? 3;
    return FaceMatchConfig(
      verifiedThreshold: verified.clamp(0.40, 0.95),
      singleCandidateThreshold: single.clamp(verified, 0.95),
      ambiguousFloor: min(ambiguous, verified - 0.04).clamp(0.20, 0.85),
      minMargin: margin.clamp(0.0, 0.50),
      requiredConsecutiveFrames: frames.clamp(2, 8),
      calibratedOnDataset: calibrated,
      calibrationNotes: json['calibration_notes']?.toString(),
    );
  }
}

class LivenessConfig {
  final double minTemporalMad;
  final double maxTemporalMad;
  final double minLandmarkDeltaPx;
  final double maxGlareFraction;
  final double maxMoireRatio;

  const LivenessConfig({
    this.minTemporalMad = 0.70,
    this.maxTemporalMad = 35.0,
    this.minLandmarkDeltaPx = 0.35,
    this.maxGlareFraction = 0.18,
    this.maxMoireRatio = 1.85,
  });

  static const LivenessConfig standard = LivenessConfig();

  factory LivenessConfig.fromJson(Map<String, dynamic> json) {
    return LivenessConfig(
      minTemporalMad:
          ((json['min_temporal_mad'] as num?)?.toDouble() ?? 0.70).clamp(0.1, 20.0),
      maxGlareFraction:
          ((json['max_glare_fraction'] as num?)?.toDouble() ?? 0.18).clamp(0.02, 0.80),
      maxMoireRatio:
          ((json['max_moire_ratio'] as num?)?.toDouble() ?? 1.85).clamp(1.10, 5.00),
    );
  }
}

/// Quality thresholds applied identically to Windows enrolment, Android
/// verification, and offline dataset evaluation.
class FaceQualityConfig {
  final double minBoxFraction;
  final double minBoxPixels;
  final double minEyeDistancePx;
  final double maxRollDegrees;
  final double maxYawRatio;
  final double minMeanLuma;
  final double maxMeanLuma;
  final double minLumaStdDev;
  final double minSharpnessLaplacianVar;
  final double minEyeBandStdDev;
  final double minLowerFaceStdDev;
  final double maxEdgeClipFraction;

  const FaceQualityConfig({
    this.minBoxFraction = 0.15,
    this.minBoxPixels = 72.0,
    this.minEyeDistancePx = 26.0,
    this.maxRollDegrees = 15.0,
    this.maxYawRatio = 0.28,
    this.minMeanLuma = 48.0,
    this.maxMeanLuma = 228.0,
    this.minLumaStdDev = 15.0,
    this.minSharpnessLaplacianVar = 18.0,
    this.minEyeBandStdDev = 9.0,
    this.minLowerFaceStdDev = 9.0,
    this.maxEdgeClipFraction = 0.04,
  });

  static const FaceQualityConfig standard = FaceQualityConfig();

  factory FaceQualityConfig.fromJson(Map<String, dynamic> json) {
    return FaceQualityConfig(
      minBoxFraction: (json['min_box_fraction'] as num?)?.toDouble() ?? 0.15,
      minBoxPixels: (json['min_box_pixels'] as num?)?.toDouble() ?? 72.0,
      minEyeDistancePx: (json['min_eye_distance_px'] as num?)?.toDouble() ?? 26.0,
      maxRollDegrees: (json['max_roll_degrees'] as num?)?.toDouble() ?? 15.0,
      maxYawRatio: (json['max_yaw_ratio'] as num?)?.toDouble() ?? 0.28,
      minMeanLuma: (json['min_mean_luma'] as num?)?.toDouble() ?? 48.0,
      maxMeanLuma: (json['max_mean_luma'] as num?)?.toDouble() ?? 228.0,
      minLumaStdDev: (json['min_luma_std_dev'] as num?)?.toDouble() ?? 15.0,
      minSharpnessLaplacianVar:
          ((json['min_sharpness_laplacian_var'] as num?)?.toDouble() ?? 18.0)
              .clamp(5.0, 200.0),
      minEyeBandStdDev: (json['min_eye_band_std_dev'] as num?)?.toDouble() ?? 9.0,
      minLowerFaceStdDev: (json['min_lower_face_std_dev'] as num?)?.toDouble() ?? 9.0,
      maxEdgeClipFraction:
          (json['max_edge_clip_fraction'] as num?)?.toDouble() ?? 0.04,
    );
  }

  Map<String, dynamic> toMap() => {
        'min_box_fraction': minBoxFraction,
        'min_box_pixels': minBoxPixels,
        'min_eye_distance_px': minEyeDistancePx,
        'max_roll_degrees': maxRollDegrees,
        'max_yaw_ratio': maxYawRatio,
        'min_mean_luma': minMeanLuma,
        'max_mean_luma': maxMeanLuma,
        'min_luma_std_dev': minLumaStdDev,
        'min_sharpness_laplacian_var': minSharpnessLaplacianVar,
        'min_eye_band_std_dev': minEyeBandStdDev,
        'min_lower_face_std_dev': minLowerFaceStdDev,
        'max_edge_clip_fraction': maxEdgeClipFraction,
      };
}

class FaceQualityResult {
  final bool passed;
  final String? failureReason;
  final double sharpnessLaplacianVar;
  final double meanLuma;
  final double lumaStdDev;
  final double eyeDistancePx;
  final double rollDegrees;
  final double yawRatio;
  final double eyeBandStdDev;
  final double lowerFaceStdDev;

  const FaceQualityResult({
    required this.passed,
    this.failureReason,
    required this.sharpnessLaplacianVar,
    required this.meanLuma,
    required this.lumaStdDev,
    required this.eyeDistancePx,
    required this.rollDegrees,
    required this.yawRatio,
    required this.eyeBandStdDev,
    required this.lowerFaceStdDev,
  });
}

class CanonicalFrame {
  final img.Image uprightRgb;
  Uint8List? _canonicalPng;
  Uint8List? _bgrBytes;
  Uint8List? _rgbBytes;
  double? _meanLuma;
  bool lowLightEnhanced;

  CanonicalFrame({
    required this.uprightRgb,
    Uint8List? canonicalBytes,
    this.lowLightEnhanced = false,
  }) : _canonicalPng = canonicalBytes;

  int get width => uprightRgb.width;
  int get height => uprightRgb.height;

  /// Fast sampled mean luminance (0..255) computed once per frame.
  double get meanLuma =>
      _meanLuma ??= FacePreprocessor.estimateMeanLuma(rgbBytes);

  /// Tightly packed RGB bytes (`width * height * 3`) for fast isolate transfer
  /// without re-encoding or per-pixel boxing.
  Uint8List get rgbBytes =>
      _rgbBytes ??= uprightRgb.getBytes(order: img.ChannelOrder.rgb);

  /// Tightly packed OpenCV `CV_8UC3` BGR bytes (`width * height * 3`) used by
  /// `FaceDetector.detectFacesFromMatBytes` with zero PNG encode/decode.
  Uint8List get bgrBytes {
    final cached = _bgrBytes;
    if (cached != null) return cached;
    final src = rgbBytes;
    final out = Uint8List(src.length);
    for (int i = 0; i + 2 < src.length; i += 3) {
      out[i] = src[i + 2];
      out[i + 1] = src[i + 1];
      out[i + 2] = src[i];
    }
    _bgrBytes = out;
    return out;
  }

  /// Lazily encoded PNG bytes for callers/tests requiring encoded image bytes.
  Uint8List get canonicalBytes =>
      _canonicalPng ??= Uint8List.fromList(img.encodePng(uprightRgb));
}

/// Shared image canonicalization & alignment used across Windows desktop,
/// Android mobile, and evaluation scripts so pixel inputs match 1:1.
class FacePreprocessor {
  static const int arcFaceInputSize = 112;
  static const int maxCanonicalDimension = 960;
  static const double lowLightLumaThreshold = 85.0;

  /// Estimates frame brightness (0..255) via strided sampling in < 0.1 ms.
  static double estimateMeanLuma(Uint8List rgbBytes) {
    final pixelCount = rgbBytes.length ~/ 3;
    if (pixelCount <= 0) return 0.0;
    final step = max(1, pixelCount ~/ 1200);
    double sum = 0.0;
    int samples = 0;
    for (int p = 0; p < pixelCount; p += step) {
      final i = p * 3;
      sum += 0.299 * rgbBytes[i] +
          0.587 * rgbBytes[i + 1] +
          0.114 * rgbBytes[i + 2];
      samples++;
    }
    return samples > 0 ? (sum / samples) : 0.0;
  }

  /// Adaptive low-light enhancer: runs **only** when `meanLuma < 85.0`.
  /// Applies a 256-entry adaptive gamma LUT + 4x4 tiled Y-channel CLAHE
  /// (clip limit 2.5) while keeping the image positive and preserving colors.
  /// Returns the brightened BGR bytes (`width * height * 3`) for fast
  /// face detection without mutating the original image used for ArcFace.
  static ({Uint8List bgrBytes, bool applied, double meanLuma})
      buildDetectionBgrMaybeEnhanced(CanonicalFrame frame) {
    final rgb = frame.rgbBytes;
    final luma = frame.meanLuma;
    if (luma >= lowLightLumaThreshold || rgb.isEmpty) {
      return (bgrBytes: frame.bgrBytes, applied: false, meanLuma: luma);
    }

    final enhancedRgb = enhanceLowLightRgbBytes(
      rgb,
      width: frame.width,
      height: frame.height,
      meanLuma: luma,
    );
    frame.lowLightEnhanced = true;

    final bgr = Uint8List(enhancedRgb.length);
    for (int i = 0; i + 2 < enhancedRgb.length; i += 3) {
      bgr[i] = enhancedRgb[i + 2];
      bgr[i + 1] = enhancedRgb[i + 1];
      bgr[i + 2] = enhancedRgb[i];
    }
    return (bgrBytes: bgr, applied: true, meanLuma: luma);
  }

  /// Applies adaptive gamma + tiled Y-channel CLAHE to tightly packed RGB bytes
  /// when `meanLuma < lowLightLumaThreshold`.
  static Uint8List enhanceLowLightRgbBytes(
    Uint8List rgb, {
    required int width,
    required int height,
    double? meanLuma,
    double clipLimit = 2.5,
    int tilesX = 4,
    int tilesY = 4,
  }) {
    final luma = meanLuma ?? estimateMeanLuma(rgb);
    if (luma >= lowLightLumaThreshold ||
        width <= 0 ||
        height <= 0 ||
        rgb.length < width * height * 3) {
      return rgb;
    }

    // Smoothly map brightness [0..85] -> gamma [0.45..0.72]
    final t = (luma / lowLightLumaThreshold).clamp(0.0, 1.0);
    final gamma = 0.45 + 0.27 * t;
    final gammaLut = Uint8List(256);
    for (int i = 0; i < 256; i++) {
      gammaLut[i] = (pow(i / 255.0, gamma) * 255.0).round().clamp(0, 255);
    }

    final pixelCount = width * height;
    final yBuf = Uint8List(pixelCount);
    final uBuf = Int16List(pixelCount);
    final vBuf = Int16List(pixelCount);

    // 1. Convert RGB -> YUV and apply gamma only on luminance Y
    for (int p = 0; p < pixelCount; p++) {
      final i = p * 3;
      final r = rgb[i];
      final g = rgb[i + 1];
      final b = rgb[i + 2];
      final yRaw = (0.299 * r + 0.587 * g + 0.114 * b).round().clamp(0, 255);
      final yGamma = gammaLut[yRaw];
      yBuf[p] = yGamma;
      uBuf[p] = ((-0.168736 * r - 0.331264 * g + 0.5 * b)).round();
      vBuf[p] = ((0.5 * r - 0.418688 * g - 0.081312 * b)).round();
    }

    // 2. Tiled Y-channel CLAHE (clip + redistribute + CDF LUT per tile)
    final gridX = max(1, min(tilesX, width));
    final gridY = max(1, min(tilesY, height));
    final tileW = width / gridX;
    final tileH = height / gridY;
    final luts = List<Uint8List>.generate(gridX * gridY, (_) => Uint8List(256));

    for (int ty = 0; ty < gridY; ty++) {
      final y0 = (ty * tileH).floor();
      final y1 = (ty == gridY - 1) ? height : ((ty + 1) * tileH).floor();
      for (int tx = 0; tx < gridX; tx++) {
        final x0 = (tx * tileW).floor();
        final x1 = (tx == gridX - 1) ? width : ((tx + 1) * tileW).floor();
        final hist = Int32List(256);
        int tilePixels = 0;
        for (int y = y0; y < y1; y++) {
          final row = y * width;
          for (int x = x0; x < x1; x++) {
            hist[yBuf[row + x]]++;
            tilePixels++;
          }
        }
        if (tilePixels == 0) continue;

        final limit = max(1, (clipLimit * tilePixels / 256.0).round());
        int excess = 0;
        for (int b = 0; b < 256; b++) {
          if (hist[b] > limit) {
            excess += hist[b] - limit;
            hist[b] = limit;
          }
        }
        final addAll = excess ~/ 256;
        final rem = excess % 256;
        for (int b = 0; b < 256; b++) {
          hist[b] += addAll + (b < rem ? 1 : 0);
        }

        final lut = luts[ty * gridX + tx];
        int cdf = 0;
        final scale = 255.0 / tilePixels;
        for (int b = 0; b < 256; b++) {
          cdf += hist[b];
          lut[b] = (cdf * scale).round().clamp(0, 255);
        }
      }
    }

    // 3. Bilinearly blend tile LUTs and reconstruct positive RGB
    final out = Uint8List(rgb.length);
    for (int y = 0; y < height; y++) {
      final fy = ((y + 0.5) / tileH) - 0.5;
      final ty0 = fy.floor().clamp(0, gridY - 1);
      final ty1 = (ty0 + 1).clamp(0, gridY - 1);
      final wy = (fy - ty0).clamp(0.0, 1.0);
      final row = y * width;

      for (int x = 0; x < width; x++) {
        final fx = ((x + 0.5) / tileW) - 0.5;
        final tx0 = fx.floor().clamp(0, gridX - 1);
        final tx1 = (tx0 + 1).clamp(0, gridX - 1);
        final wx = (fx - tx0).clamp(0.0, 1.0);

        final p = row + x;
        final yv = yBuf[p];
        final v00 = luts[ty0 * gridX + tx0][yv];
        final v10 = luts[ty0 * gridX + tx1][yv];
        final v01 = luts[ty1 * gridX + tx0][yv];
        final v11 = luts[ty1 * gridX + tx1][yv];
        final top = v00 + (v10 - v00) * wx;
        final bot = v01 + (v11 - v01) * wx;
        final yEnh = top + (bot - top) * wy;

        final u = uBuf[p];
        final v = vBuf[p];
        final i = p * 3;
        out[i] = (yEnh + 1.402 * v).round().clamp(0, 255);
        out[i + 1] = (yEnh - 0.344136 * u - 0.714136 * v).round().clamp(0, 255);
        out[i + 2] = (yEnh + 1.772 * u).round().clamp(0, 255);
      }
    }
    return out;
  }

  /// Convenience [img.Image] wrapper around [enhanceLowLightRgbBytes].
  static img.Image enhanceLowLightForDetection(
    img.Image src, {
    double? meanLuma,
  }) {
    final rgb = src.getBytes(order: img.ChannelOrder.rgb);
    final luma = meanLuma ?? estimateMeanLuma(rgb);
    if (luma >= lowLightLumaThreshold) return src;
    final enhanced = enhanceLowLightRgbBytes(
      rgb,
      width: src.width,
      height: src.height,
      meanLuma: luma,
    );
    return img.Image.fromBytes(
      width: src.width,
      height: src.height,
      bytes: enhanced.buffer,
      numChannels: 3,
      order: img.ChannelOrder.rgb,
    );
  }

  static int rotationToDegrees(CameraFrameRotation? rot) {
    if (rot == CameraFrameRotation.cw90) return 90;
    if (rot == CameraFrameRotation.cw180) return 180;
    if (rot == CameraFrameRotation.cw270) return 270;
    return 0;
  }

  static String formatHexHeader(Uint8List bytes, {int maxBytes = 12}) {
    if (bytes.isEmpty) return '';
    return bytes
        .take(maxBytes)
        .map((b) => b.toRadixString(16).padLeft(2, '0').toUpperCase())
        .join(' ');
  }

  static void logCaptureDiagnostics({
    required String stage,
    String? cameraPlugin,
    String? filePath,
    required Uint8List bytes,
    String? note,
  }) {
    final platformName = kIsWeb ? 'web' : Platform.operatingSystem;
    final pluginLabel = cameraPlugin ??
        (!kIsWeb && (Platform.isWindows || Platform.isLinux || Platform.isMacOS)
            ? 'camera_desktop'
            : 'camera');
    debugPrint(
      '[FaceCapture] stage=$stage platform=$platformName plugin=$pluginLabel '
      'path=${filePath ?? '<memory-stream>'} len=${bytes.length} '
      'first12=[${formatHexHeader(bytes)}]'
      '${note != null ? ' note=$note' : ''}',
    );
  }

  /// Normalizes a decoded [img.Image] into a canonical upright 3-channel RGB
  /// frame with zero eager PNG encoding on the hot live-scan path.
  static CanonicalFrame _toCanonicalFrame(
    img.Image src, {
    required bool bakeExif,
  }) {
    final oriented = bakeExif ? img.bakeOrientation(src) : src;
    final upright = _normalizeImageGeometry(oriented);
    return CanonicalFrame(uprightRgb: upright);
  }

  /// Converts encoded image bytes (JPEG/PNG/BMP from `takePicture()` or files)
  /// into an upright 3-channel RGB image with EXIF orientation baked in.
  static CanonicalFrame? canonicalizeImageBytes(
    Uint8List rawBytes, {
    String? sourceLabel,
    String? filePath,
  }) {
    if (rawBytes.isEmpty) {
      logCaptureDiagnostics(
        stage: sourceLabel ?? 'canonicalizeImageBytes',
        filePath: filePath,
        bytes: rawBytes,
        note: 'empty-bytes',
      );
      return null;
    }
    try {
      final decoded = img.decodeImage(rawBytes);
      if (decoded == null || decoded.width <= 0 || decoded.height <= 0) {
        logCaptureDiagnostics(
          stage: sourceLabel ?? 'canonicalizeImageBytes',
          filePath: filePath,
          bytes: rawBytes,
          note: 'decode-returned-null',
        );
        return null;
      }
      return _toCanonicalFrame(decoded, bakeExif: true);
    } catch (e) {
      logCaptureDiagnostics(
        stage: sourceLabel ?? 'canonicalizeImageBytes',
        filePath: filePath,
        bytes: rawBytes,
        note: 'decode-exception:$e',
      );
      return null;
    }
  }

  /// Converts a live `CameraImage` (Android YUV420 / NV21 / JPEG or desktop BGRA8888/RGBA)
  /// into the exact same upright 3-channel RGB + PNG canonical representation.
  static CanonicalFrame? canonicalizeCameraImage(
    CameraImage image, {
    int rotationDegrees = 0,
    String? sourceLabel,
  }) {
    final firstPlane = image.planes.isNotEmpty
        ? image.planes.first.bytes
        : Uint8List(0);
    if (image.width <= 0 ||
        image.height <= 0 ||
        image.planes.isEmpty ||
        image.planes.every((p) => p.bytes.isEmpty)) {
      logCaptureDiagnostics(
        stage: sourceLabel ?? 'canonicalizeCameraImage',
        bytes: firstPlane,
        note:
            'empty-camera-image ${image.width}x${image.height} group=${image.format.group} planes=${image.planes.length}',
      );
      return null;
    }
    final rgb = _cameraImageToRgb(image);
    if (rgb == null) {
      logCaptureDiagnostics(
        stage: sourceLabel ?? 'canonicalizeCameraImage',
        bytes: firstPlane,
        note:
            'unsupported-or-short-planes ${image.width}x${image.height} group=${image.format.group} raw=${image.format.raw} planes=${image.planes.length}',
      );
      return null;
    }
    final rotated = (rotationDegrees % 360 == 0)
        ? rgb
        : img.copyRotate(rgb, angle: rotationDegrees);
    return _toCanonicalFrame(rotated, bakeExif: false);
  }

  static img.Image _normalizeImageGeometry(img.Image src) {
    img.Image rgb = src.numChannels == 3 ? src : src.convert(numChannels: 3);
    final maxSide = max(rgb.width, rgb.height);
    if (maxSide > maxCanonicalDimension) {
      final scale = maxCanonicalDimension / maxSide;
      rgb = img.copyResize(
        rgb,
        width: max(1, (rgb.width * scale).round()),
        height: max(1, (rgb.height * scale).round()),
        interpolation: img.Interpolation.linear,
      );
    }
    return rgb;
  }

  static img.Image? _cameraImageToRgb(CameraImage image) {
    final w = image.width;
    final h = image.height;
    if (w <= 0 || h <= 0 || image.planes.isEmpty) return null;

    if (image.format.group == ImageFormatGroup.jpeg) {
      final bytes = image.planes[0].bytes;
      if (bytes.isEmpty) return null;
      return img.decodeImage(bytes);
    }

    if (image.format.group == ImageFormatGroup.bgra8888 ||
        image.planes.length == 1) {
      final plane = image.planes[0];
      final bytes = plane.bytes;
      final rowStride = plane.bytesPerRow;
      final pixelStride = plane.bytesPerPixel ?? 4;
      if (bytes.isEmpty || rowStride < w * pixelStride) return null;
      final rawUpper = image.format.raw?.toString().toUpperCase() ?? '';
      final isRgba = rawUpper.contains('RGBA');
      final rgbBytes = Uint8List(w * h * 3);
      int dst = 0;
      for (int y = 0; y < h; y++) {
        final rowStart = y * rowStride;
        for (int x = 0; x < w; x++) {
          final idx = rowStart + x * pixelStride;
          if (idx + 2 >= bytes.length) return null;
          final c0 = bytes[idx];
          final c1 = bytes[idx + 1];
          final c2 = bytes[idx + 2];
          if (isRgba) {
            rgbBytes[dst++] = c0;
            rgbBytes[dst++] = c1;
            rgbBytes[dst++] = c2;
          } else {
            rgbBytes[dst++] = c2;
            rgbBytes[dst++] = c1;
            rgbBytes[dst++] = c0;
          }
        }
      }
      return img.Image.fromBytes(
        width: w,
        height: h,
        bytes: rgbBytes.buffer,
        numChannels: 3,
        order: img.ChannelOrder.rgb,
      );
    }

    if (image.format.group == ImageFormatGroup.yuv420 &&
        image.planes.length >= 3) {
      final yPlane = image.planes[0];
      final uPlane = image.planes[1];
      final vPlane = image.planes[2];
      final yBytes = yPlane.bytes;
      final uBytes = uPlane.bytes;
      final vBytes = vPlane.bytes;
      final yRowStride = yPlane.bytesPerRow;
      final uRowStride = uPlane.bytesPerRow;
      final uPixelStride = uPlane.bytesPerPixel ?? 1;
      final vRowStride = vPlane.bytesPerRow;
      final vPixelStride = vPlane.bytesPerPixel ?? 1;
      final rgbBytes = Uint8List(w * h * 3);
      int dst = 0;

      for (int y = 0; y < h; y++) {
        final yRow = y * yRowStride;
        final uRow = (y >> 1) * uRowStride;
        final vRow = (y >> 1) * vRowStride;
        for (int x = 0; x < w; x++) {
          final yIdx = yRow + x;
          final uIdx = uRow + (x >> 1) * uPixelStride;
          final vIdx = vRow + (x >> 1) * vPixelStride;
          if (yIdx >= yBytes.length ||
              uIdx >= uBytes.length ||
              vIdx >= vBytes.length) {
            return null;
          }
          final yVal = yBytes[yIdx];
          final uVal = uBytes[uIdx] - 128;
          final vVal = vBytes[vIdx] - 128;

          rgbBytes[dst++] = (yVal + ((1436 * vVal) >> 10)).clamp(0, 255);
          rgbBytes[dst++] = (yVal - ((352 * uVal + 731 * vVal) >> 10)).clamp(0, 255);
          rgbBytes[dst++] = (yVal + ((1815 * uVal) >> 10)).clamp(0, 255);
        }
      }
      return img.Image.fromBytes(
        width: w,
        height: h,
        bytes: rgbBytes.buffer,
        numChannels: 3,
        order: img.ChannelOrder.rgb,
      );
    }

    if (image.format.group == ImageFormatGroup.nv21 && image.planes.length >= 2) {
      final yPlane = image.planes[0];
      final vuPlane = image.planes[1];
      final yBytes = yPlane.bytes;
      final vuBytes = vuPlane.bytes;
      final yRowStride = yPlane.bytesPerRow;
      final vuRowStride = vuPlane.bytesPerRow;
      final rgbBytes = Uint8List(w * h * 3);
      int dst = 0;

      for (int y = 0; y < h; y++) {
        final yRow = y * yRowStride;
        final vuRow = (y >> 1) * vuRowStride;
        for (int x = 0; x < w; x++) {
          final yIdx = yRow + x;
          final vuIdx = vuRow + (x & ~1);
          if (yIdx >= yBytes.length || vuIdx + 1 >= vuBytes.length) {
            return null;
          }
          final yVal = yBytes[yIdx];
          final vVal = vuBytes[vuIdx] - 128;
          final uVal = vuBytes[vuIdx + 1] - 128;
          rgbBytes[dst++] = (yVal + ((1436 * vVal) >> 10)).clamp(0, 255);
          rgbBytes[dst++] = (yVal - ((352 * uVal + 731 * vVal) >> 10)).clamp(0, 255);
          rgbBytes[dst++] = (yVal + ((1815 * uVal) >> 10)).clamp(0, 255);
        }
      }
      return img.Image.fromBytes(
        width: w,
        height: h,
        bytes: rgbBytes.buffer,
        numChannels: 3,
        order: img.ChannelOrder.rgb,
      );
    }

    return null;
  }

  /// Aligns a face to 112x112 using InsightFace 2-eye similarity transform.
  /// Orders the two detected eye keypoints by image X so mirrored cameras never
  /// flip the alignment upside down.
  static img.Image alignFace112(img.Image src, face_tflite.Face face) {
    final box = face.boundingBox;
    final leftEye = face.landmarks.leftEye;
    final rightEye = face.landmarks.rightEye;
    return alignFace112FromCoords(
      src,
      boxLeft: box.left,
      boxTop: box.top,
      boxWidth: box.width,
      boxHeight: box.height,
      leftEyeX: leftEye?.x,
      leftEyeY: leftEye?.y,
      rightEyeX: rightEye?.x,
      rightEyeY: rightEye?.y,
    );
  }

  /// Coordinate-based similarity alignment usable inside background isolates
  /// without needing `face_detection_tflite` `Face` objects.
  static img.Image alignFace112FromCoords(
    img.Image src, {
    required double boxLeft,
    required double boxTop,
    required double boxWidth,
    required double boxHeight,
    double? leftEyeX,
    double? leftEyeY,
    double? rightEyeX,
    double? rightEyeY,
  }) {
    if (leftEyeX == null ||
        leftEyeY == null ||
        rightEyeX == null ||
        rightEyeY == null) {
      final x = boxLeft.round().clamp(0, src.width - 1);
      final y = boxTop.round().clamp(0, src.height - 1);
      final w = boxWidth.round().clamp(1, src.width - x);
      final h = boxHeight.round().clamp(1, src.height - y);
      final cropped = img.copyCrop(src, x: x, y: y, width: w, height: h);
      return img.copyResize(
        cropped,
        width: arcFaceInputSize,
        height: arcFaceInputSize,
        interpolation: img.Interpolation.linear,
      );
    }

    // Viewer-left eye must map to tLeftX (38.2946), viewer-right to tRightX (73.5318).
    final bool swapEyes = leftEyeX > rightEyeX;
    final double lx = swapEyes ? rightEyeX : leftEyeX;
    final double ly = swapEyes ? rightEyeY : leftEyeY;
    final double rx = swapEyes ? leftEyeX : rightEyeX;
    final double ry = swapEyes ? leftEyeY : rightEyeY;

    const double tLeftX = 38.2946;
    const double tLeftY = 51.6963;
    const double tRightX = 73.5318;
    const double tRightY = 51.5014;
    const double tMidX = (tLeftX + tRightX) * 0.5;
    const double tMidY = (tLeftY + tRightY) * 0.5;
    const double tVecX = tRightX - tLeftX;
    const double tVecY = tRightY - tLeftY;
    const double denom = tVecX * tVecX + tVecY * tVecY;

    final double sMidX = (lx + rx) * 0.5;
    final double sMidY = (ly + ry) * 0.5;
    final double sVecX = rx - lx;
    final double sVecY = ry - ly;

    final double a = (sVecX * tVecX + sVecY * tVecY) / denom;
    final double b = (sVecY * tVecX - sVecX * tVecY) / denom;

    final out = img.Image(width: arcFaceInputSize, height: arcFaceInputSize);
    for (int v = 0; v < arcFaceInputSize; v++) {
      final double dv = v - tMidY;
      for (int u = 0; u < arcFaceInputSize; u++) {
        final double du = u - tMidX;
        final double sx = sMidX + a * du - b * dv;
        final double sy = sMidY + b * du + a * dv;

        final int x0 = sx.floor();
        final int y0 = sy.floor();
        final int x1 = x0 + 1;
        final int y1 = y0 + 1;
        final double wx = sx - x0;
        final double wy = sy - y0;

        final p00 = src.getPixel(x0.clamp(0, src.width - 1), y0.clamp(0, src.height - 1));
        final p10 = src.getPixel(x1.clamp(0, src.width - 1), y0.clamp(0, src.height - 1));
        final p01 = src.getPixel(x0.clamp(0, src.width - 1), y1.clamp(0, src.height - 1));
        final p11 = src.getPixel(x1.clamp(0, src.width - 1), y1.clamp(0, src.height - 1));

        final double r = (1 - wy) * ((1 - wx) * p00.r + wx * p10.r) +
            wy * ((1 - wx) * p01.r + wx * p11.r);
        final double g = (1 - wy) * ((1 - wx) * p00.g + wx * p10.g) +
            wy * ((1 - wx) * p01.g + wx * p11.g);
        final double bl = (1 - wy) * ((1 - wx) * p00.b + wx * p10.b) +
            wy * ((1 - wx) * p01.b + wx * p11.b);

        out.setPixelRgb(
          u,
          v,
          r.round().clamp(0, 255),
          g.round().clamp(0, 255),
          bl.round().clamp(0, 255),
        );
      }
    }
    return out;
  }

  /// Evaluates face size, framing, head pose (roll/yaw/pitch), brightness,
  /// contrast, sharpness (Laplacian variance), and occlusion (covered face).
  static FaceQualityResult evaluateFaceQuality({
    required img.Image uprightRgb,
    required face_tflite.Face face,
    img.Image? aligned112,
    FaceQualityConfig config = FaceQualityConfig.standard,
  }) {
    final box = face.boundingBox;
    final rawLeft = face.landmarks.leftEye;
    final rawRight = face.landmarks.rightEye;
    final nose = face.landmarks.noseTip;
    final mouth = face.landmarks.mouth;
    return evaluateFaceQualityFromCoords(
      uprightRgb: uprightRgb,
      boxLeft: box.left,
      boxTop: box.top,
      boxRight: box.right,
      boxBottom: box.bottom,
      leftEyeX: rawLeft?.x,
      leftEyeY: rawLeft?.y,
      rightEyeX: rawRight?.x,
      rightEyeY: rawRight?.y,
      noseX: nose?.x,
      noseY: nose?.y,
      mouthX: mouth?.x,
      mouthY: mouth?.y,
      aligned112: aligned112,
      config: config,
    );
  }

  static FaceQualityResult evaluateFaceQualityFromCoords({
    required img.Image uprightRgb,
    required double boxLeft,
    required double boxTop,
    required double boxRight,
    required double boxBottom,
    double? leftEyeX,
    double? leftEyeY,
    double? rightEyeX,
    double? rightEyeY,
    double? noseX,
    double? noseY,
    double? mouthX,
    double? mouthY,
    img.Image? aligned112,
    FaceQualityConfig config = FaceQualityConfig.standard,
  }) {
    final w = uprightRgb.width;
    final h = uprightRgb.height;
    final boxWidth = boxRight - boxLeft;
    final boxHeight = boxBottom - boxTop;

    // 1. Clipped face edge guard
    final clipMarginX = boxWidth * config.maxEdgeClipFraction;
    final clipMarginY = boxHeight * config.maxEdgeClipFraction;
    if (boxLeft < -clipMarginX ||
        boxTop < -clipMarginY ||
        boxRight > w + clipMarginX ||
        boxBottom > h + clipMarginY) {
      return const FaceQualityResult(
        passed: false,
        failureReason: 'Face partially outside frame — center full face inside camera.',
        sharpnessLaplacianVar: 0,
        meanLuma: 0,
        lumaStdDev: 0,
        eyeDistancePx: 0,
        rollDegrees: 0,
        yawRatio: 0,
        eyeBandStdDev: 0,
        lowerFaceStdDev: 0,
      );
    }

    // 2. Tiny face check
    if (boxWidth < w * config.minBoxFraction ||
        boxHeight < h * config.minBoxFraction ||
        boxWidth < config.minBoxPixels ||
        boxHeight < config.minBoxPixels) {
      return const FaceQualityResult(
        passed: false,
        failureReason: 'Face too small / far away — move closer to the camera.',
        sharpnessLaplacianVar: 0,
        meanLuma: 0,
        lumaStdDev: 0,
        eyeDistancePx: 0,
        rollDegrees: 0,
        yawRatio: 0,
        eyeBandStdDev: 0,
        lowerFaceStdDev: 0,
      );
    }

    // 3. Landmark presence check (missing landmarks indicate covering or extreme pose)
    if (leftEyeX == null ||
        leftEyeY == null ||
        rightEyeX == null ||
        rightEyeY == null) {
      return const FaceQualityResult(
        passed: false,
        failureReason: 'Eyes not clearly visible — remove sunglasses/covering and look straight.',
        sharpnessLaplacianVar: 0,
        meanLuma: 0,
        lumaStdDev: 0,
        eyeDistancePx: 0,
        rollDegrees: 0,
        yawRatio: 0,
        eyeBandStdDev: 0,
        lowerFaceStdDev: 0,
      );
    }

    final bool swapEyes = leftEyeX > rightEyeX;
    final double lx = swapEyes ? rightEyeX : leftEyeX;
    final double ly = swapEyes ? rightEyeY : leftEyeY;
    final double rx = swapEyes ? leftEyeX : rightEyeX;
    final double ry = swapEyes ? leftEyeY : rightEyeY;
    final dx = rx - lx;
    final dy = ry - ly;
    final eyeDist = sqrt(dx * dx + dy * dy);
    if (eyeDist < config.minEyeDistancePx) {
      return FaceQualityResult(
        passed: false,
        failureReason: 'Face resolution too low — move closer to the camera.',
        sharpnessLaplacianVar: 0,
        meanLuma: 0,
        lumaStdDev: 0,
        eyeDistancePx: eyeDist,
        rollDegrees: 0,
        yawRatio: 0,
        eyeBandStdDev: 0,
        lowerFaceStdDev: 0,
      );
    }

    // 4. Roll angle (head tilt)
    final rollDeg = atan2(dy.abs(), dx.abs()) * 180.0 / pi;
    if (rollDeg > config.maxRollDegrees) {
      return FaceQualityResult(
        passed: false,
        failureReason: 'Head tilted (${rollDeg.toStringAsFixed(0)}°) — keep your head level.',
        sharpnessLaplacianVar: 0,
        meanLuma: 0,
        lumaStdDev: 0,
        eyeDistancePx: eyeDist,
        rollDegrees: rollDeg,
        yawRatio: 0,
        eyeBandStdDev: 0,
        lowerFaceStdDev: 0,
      );
    }

    if (noseX == null || noseY == null || mouthX == null || mouthY == null) {
      return FaceQualityResult(
        passed: false,
        failureReason: 'Nose or mouth occluded/unclear — uncover face and look at camera.',
        sharpnessLaplacianVar: 0,
        meanLuma: 0,
        lumaStdDev: 0,
        eyeDistancePx: eyeDist,
        rollDegrees: rollDeg,
        yawRatio: 0,
        eyeBandStdDev: 0,
        lowerFaceStdDev: 0,
      );
    }

    // 5. Yaw & pitch estimation from 2-eye line, nose, and mouth
    final eyeMidX = (lx + rx) * 0.5;
    final eyeMidY = (ly + ry) * 0.5;
    final ux = dx / eyeDist;
    final uy = dy / eyeDist;
    final noseRelX = (noseX - eyeMidX) * ux + (noseY - eyeMidY) * uy;
    final yawRatio = (noseRelX / eyeDist).abs();
    if (yawRatio > config.maxYawRatio) {
      return FaceQualityResult(
        passed: false,
        failureReason: 'Face turned sideways — look straight into the camera.',
        sharpnessLaplacianVar: 0,
        meanLuma: 0,
        lumaStdDev: 0,
        eyeDistancePx: eyeDist,
        rollDegrees: rollDeg,
        yawRatio: yawRatio,
        eyeBandStdDev: 0,
        lowerFaceStdDev: 0,
      );
    }

    final nx = -uy;
    final ny = ux;
    final noseDown = ((noseX - eyeMidX) * nx + (noseY - eyeMidY) * ny) / eyeDist;
    final mouthDown = ((mouthX - eyeMidX) * nx + (mouthY - eyeMidY) * ny) / eyeDist;
    if (noseDown < 0.16 || noseDown > 0.95 || mouthDown < noseDown + 0.10 || mouthDown > 1.60) {
      return FaceQualityResult(
        passed: false,
        failureReason: 'Head angled up or down — hold camera at eye level.',
        sharpnessLaplacianVar: 0,
        meanLuma: 0,
        lumaStdDev: 0,
        eyeDistancePx: eyeDist,
        rollDegrees: rollDeg,
        yawRatio: yawRatio,
        eyeBandStdDev: 0,
        lowerFaceStdDev: 0,
      );
    }

    // 6. Brightness & contrast inside core face box (center 70%)
    final crop = aligned112 ??
        alignFace112FromCoords(
          uprightRgb,
          boxLeft: boxLeft,
          boxTop: boxTop,
          boxWidth: boxWidth,
          boxHeight: boxHeight,
          leftEyeX: lx,
          leftEyeY: ly,
          rightEyeX: rx,
          rightEyeY: ry,
        );
    final boxStats = _lumaStats(crop, x0: 16, y0: 16, x1: 96, y1: 96);
    if (boxStats.mean < config.minMeanLuma) {
      return FaceQualityResult(
        passed: false,
        failureReason: 'Face too dark — move to a brighter area.',
        sharpnessLaplacianVar: 0,
        meanLuma: boxStats.mean,
        lumaStdDev: boxStats.stdDev,
        eyeDistancePx: eyeDist,
        rollDegrees: rollDeg,
        yawRatio: yawRatio,
        eyeBandStdDev: 0,
        lowerFaceStdDev: 0,
      );
    }
    if (boxStats.mean > config.maxMeanLuma) {
      return FaceQualityResult(
        passed: false,
        failureReason: 'Face overexposed / washed out — avoid harsh backlight or glare.',
        sharpnessLaplacianVar: 0,
        meanLuma: boxStats.mean,
        lumaStdDev: boxStats.stdDev,
        eyeDistancePx: eyeDist,
        rollDegrees: rollDeg,
        yawRatio: yawRatio,
        eyeBandStdDev: 0,
        lowerFaceStdDev: 0,
      );
    }
    if (boxStats.stdDev < config.minLumaStdDev) {
      return FaceQualityResult(
        passed: false,
        failureReason: 'Low face contrast — improve lighting uniformity.',
        sharpnessLaplacianVar: 0,
        meanLuma: boxStats.mean,
        lumaStdDev: boxStats.stdDev,
        eyeDistancePx: eyeDist,
        rollDegrees: rollDeg,
        yawRatio: yawRatio,
        eyeBandStdDev: 0,
        lowerFaceStdDev: 0,
      );
    }

    // 7. Occlusion heuristic: solid eye covering (sunglasses) or lower-face covering (mask/hand)
    final eyeBand = _lumaStats(crop, x0: 20, y0: 38, x1: 92, y1: 60);
    final lowerBand = _lumaStats(crop, x0: 28, y0: 66, x1: 84, y1: 100);
    if (eyeBand.stdDev < config.minEyeBandStdDev) {
      return FaceQualityResult(
        passed: false,
        failureReason: 'Eye area appears covered or washed out — remove glasses glare/sunglasses.',
        sharpnessLaplacianVar: 0,
        meanLuma: boxStats.mean,
        lumaStdDev: boxStats.stdDev,
        eyeDistancePx: eyeDist,
        rollDegrees: rollDeg,
        yawRatio: yawRatio,
        eyeBandStdDev: eyeBand.stdDev,
        lowerFaceStdDev: lowerBand.stdDev,
      );
    }
    if (lowerBand.stdDev < config.minLowerFaceStdDev) {
      return FaceQualityResult(
        passed: false,
        failureReason: 'Lower face appears covered — remove mask, scarf, or hand.',
        sharpnessLaplacianVar: 0,
        meanLuma: boxStats.mean,
        lumaStdDev: boxStats.stdDev,
        eyeDistancePx: eyeDist,
        rollDegrees: rollDeg,
        yawRatio: yawRatio,
        eyeBandStdDev: eyeBand.stdDev,
        lowerFaceStdDev: lowerBand.stdDev,
      );
    }

    // 8. Scale-invariant sharpness via 3x3 Laplacian variance on aligned 112x112 core
    final lapVar = computeLaplacianVariance(crop, x0: 16, y0: 16, x1: 96, y1: 96);
    if (lapVar < config.minSharpnessLaplacianVar) {
      return FaceQualityResult(
        passed: false,
        failureReason: 'Image too blurry — hold steady and focus on face.',
        sharpnessLaplacianVar: lapVar,
        meanLuma: boxStats.mean,
        lumaStdDev: boxStats.stdDev,
        eyeDistancePx: eyeDist,
        rollDegrees: rollDeg,
        yawRatio: yawRatio,
        eyeBandStdDev: eyeBand.stdDev,
        lowerFaceStdDev: lowerBand.stdDev,
      );
    }

    return FaceQualityResult(
      passed: true,
      sharpnessLaplacianVar: lapVar,
      meanLuma: boxStats.mean,
      lumaStdDev: boxStats.stdDev,
      eyeDistancePx: eyeDist,
      rollDegrees: rollDeg,
      yawRatio: yawRatio,
      eyeBandStdDev: eyeBand.stdDev,
      lowerFaceStdDev: lowerBand.stdDev,
    );
  }

  static double computeLaplacianVariance(
    img.Image image, {
    required int x0,
    required int y0,
    required int x1,
    required int y1,
  }) {
    final left = max(1, x0);
    final top = max(1, y0);
    final right = min(image.width - 2, x1);
    final bottom = min(image.height - 2, y1);
    if (right <= left || bottom <= top) return 0.0;

    double sum = 0.0;
    double sumSq = 0.0;
    int count = 0;

    for (int y = top; y <= bottom; y++) {
      for (int x = left; x <= right; x++) {
        final c = _luma(image.getPixel(x, y));
        final l = _luma(image.getPixel(x - 1, y));
        final r = _luma(image.getPixel(x + 1, y));
        final u = _luma(image.getPixel(x, y - 1));
        final d = _luma(image.getPixel(x, y + 1));
        final lap = (l + r + u + d) - 4.0 * c;
        sum += lap;
        sumSq += lap * lap;
        count++;
      }
    }
    if (count == 0) return 0.0;
    final mean = sum / count;
    return max(0.0, (sumSq / count) - mean * mean);
  }

  static ({double mean, double stdDev}) _lumaStats(
    img.Image image, {
    required int x0,
    required int y0,
    required int x1,
    required int y1,
  }) {
    final left = max(0, x0);
    final top = max(0, y0);
    final right = min(image.width - 1, x1);
    final bottom = min(image.height - 1, y1);
    double sum = 0.0;
    double sumSq = 0.0;
    int n = 0;
    for (int y = top; y <= bottom; y++) {
      for (int x = left; x <= right; x++) {
        final lum = _luma(image.getPixel(x, y));
        sum += lum;
        sumSq += lum * lum;
        n++;
      }
    }
    if (n == 0) return (mean: 0.0, stdDev: 0.0);
    final mean = sum / n;
    final variance = max(0.0, (sumSq / n) - mean * mean);
    return (mean: mean, stdDev: sqrt(variance));
  }

  static double _luma(img.Pixel px) =>
      0.299 * px.r + 0.587 * px.g + 0.114 * px.b;
}

class FrameLivenessFeatures {
  final Uint8List alignedLumaDownsampled; // 28x28 grayscale grid for temporal MAD
  final double eyeCenterX;
  final double eyeCenterY;
  final double noseX;
  final double noseY;
  final double eyeDistancePx;
  final double glareFraction;
  final double moireRatio;

  const FrameLivenessFeatures({
    required this.alignedLumaDownsampled,
    required this.eyeCenterX,
    required this.eyeCenterY,
    required this.noseX,
    required this.noseY,
    required this.eyeDistancePx,
    required this.glareFraction,
    required this.moireRatio,
  });
}

class LivenessResult {
  final bool isLive;
  final String reason;
  final double temporalChangeScore;
  final double glareFraction;
  final double moireRatio;

  const LivenessResult({
    required this.isLive,
    required this.reason,
    required this.temporalChangeScore,
    required this.glareFraction,
    required this.moireRatio,
  });
}

/// Passive + multi-frame temporal anti-spoofing against still printed photos
/// and phone/tablet screens.
class LivenessChecker {
  static const String limitsExplanation =
      'RGB camera liveness checks for frame-to-frame micro-motion, frozen feeds, '
      'screen backlight glare, and LCD pixel-grid moiré. Without IR/depth sensors '
      '(like FaceID), high-resolution OLED videos showing natural blinks or carefully '
      'curved handheld photos can still bypass 2D checks, and strong 50/60Hz ambient '
      'flicker may cause occasional rejections — use Manual Verification when needed.';

  static FrameLivenessFeatures extractFeatures({
    required img.Image aligned112,
    required face_tflite.Face face,
  }) {
    final rawL = face.landmarks.leftEye;
    final rawR = face.landmarks.rightEye;
    final nose = face.landmarks.noseTip;
    return extractFeaturesFromCoords(
      aligned112: aligned112,
      leftEyeX: rawL?.x,
      leftEyeY: rawL?.y,
      rightEyeX: rawR?.x,
      rightEyeY: rawR?.y,
      noseX: nose?.x,
      noseY: nose?.y,
    );
  }

  static FrameLivenessFeatures extractFeaturesFromCoords({
    required img.Image aligned112,
    double? leftEyeX,
    double? leftEyeY,
    double? rightEyeX,
    double? rightEyeY,
    double? noseX,
    double? noseY,
  }) {
    // Downsample aligned112 (16..96) to 20x20 grid (every 4px)
    final grid = Uint8List(20 * 20);
    int idx = 0;
    for (int gy = 0; gy < 20; gy++) {
      final y = 16 + gy * 4;
      for (int gx = 0; gx < 20; gx++) {
        final x = 16 + gx * 4;
        final px = aligned112.getPixel(x, y);
        grid[idx++] = (0.299 * px.r + 0.587 * px.g + 0.114 * px.b)
            .round()
            .clamp(0, 255);
      }
    }

    // Glare & moire indicators on core face
    int total = 0;
    int saturated = 0;
    double altEnergy = 0.0;
    double gradEnergy = 0.0;

    for (int y = 16; y < 96; y++) {
      for (int x = 16; x < 94; x++) {
        final p0 = aligned112.getPixel(x, y);
        final p1 = aligned112.getPixel(x + 1, y);
        final p2 = aligned112.getPixel(x + 2, y);
        if (p0.r > 246 && p0.g > 246 && p0.b > 246) saturated++;

        final l0 = 0.299 * p0.r + 0.587 * p0.g + 0.114 * p0.b;
        final l1 = 0.299 * p1.r + 0.587 * p1.g + 0.114 * p1.b;
        final l2 = 0.299 * p2.r + 0.587 * p2.g + 0.114 * p2.b;
        // High-frequency pixel alternation (stronger under moiré / screen grid)
        altEnergy += (l0 - 2.0 * l1 + l2).abs();
        gradEnergy += (l2 - l0).abs();
        total++;
      }
    }

    final glare = total > 0 ? saturated / total : 0.0;
    final moire = gradEnergy > 1e-3 ? (altEnergy / gradEnergy) : 0.0;

    final bool hasEyes =
        leftEyeX != null && leftEyeY != null && rightEyeX != null && rightEyeY != null;
    final bool swap = hasEyes && leftEyeX > rightEyeX;
    final double? lx = hasEyes ? (swap ? rightEyeX : leftEyeX) : null;
    final double? ly = hasEyes ? (swap ? rightEyeY : leftEyeY) : null;
    final double? rx = hasEyes ? (swap ? leftEyeX : rightEyeX) : null;
    final double? ry = hasEyes ? (swap ? leftEyeY : rightEyeY) : null;

    final eyeCenterX = (lx != null && rx != null) ? (lx + rx) * 0.5 : 0.0;
    final eyeCenterY = (ly != null && ry != null) ? (ly + ry) * 0.5 : 0.0;
    final eyeDist = (lx != null && rx != null && ly != null && ry != null)
        ? sqrt(pow(rx - lx, 2) + pow(ry - ly, 2))
        : 0.0;

    return FrameLivenessFeatures(
      alignedLumaDownsampled: grid,
      eyeCenterX: eyeCenterX,
      eyeCenterY: eyeCenterY,
      noseX: noseX ?? eyeCenterX,
      noseY: noseY ?? eyeCenterY,
      eyeDistancePx: eyeDist,
      glareFraction: glare,
      moireRatio: moire,
    );
  }

  static LivenessResult verifySingleFrameArtifacts(
    FrameLivenessFeatures f, {
    double maxGlareFraction = 0.18,
    double maxMoireRatio = 1.85,
  }) {
    if (f.glareFraction > maxGlareFraction) {
      return LivenessResult(
        isLive: false,
        reason: 'Screen backlight or photo glare detected — look directly at camera without reflections.',
        temporalChangeScore: 0,
        glareFraction: f.glareFraction,
        moireRatio: f.moireRatio,
      );
    }
    if (f.moireRatio > maxMoireRatio) {
      return LivenessResult(
        isLive: false,
        reason: 'Digital screen pattern (moiré) detected — live person required.',
        temporalChangeScore: 0,
        glareFraction: f.glareFraction,
        moireRatio: f.moireRatio,
      );
    }
    return LivenessResult(
      isLive: true,
      reason: 'Single-frame artifact check passed',
      temporalChangeScore: 0,
      glareFraction: f.glareFraction,
      moireRatio: f.moireRatio,
    );
  }

  /// Evaluates natural temporal micro-motion across 2+ consecutive frames (~150-350ms apart).
  /// Rejects completely static / frozen photos or screens while allowing live faces.
  static LivenessResult verifyBurstLiveness(
    List<FrameLivenessFeatures> frames, {
    double minTemporalMad = 0.70,
    double maxTemporalMad = 35.0,
    double minLandmarkDeltaPx = 0.35,
    double maxGlareFraction = 0.18,
    double maxMoireRatio = 1.85,
  }) {
    if (frames.isEmpty) {
      return const LivenessResult(
        isLive: false,
        reason: 'No frames available for liveness check.',
        temporalChangeScore: 0,
        glareFraction: 0,
        moireRatio: 0,
      );
    }

    double maxGlare = 0.0;
    double avgMoire = 0.0;
    for (final f in frames) {
      if (f.glareFraction > maxGlare) maxGlare = f.glareFraction;
      avgMoire += f.moireRatio;
    }
    avgMoire /= frames.length;

    if (maxGlare > maxGlareFraction) {
      return LivenessResult(
        isLive: false,
        reason: 'Screen/photo glare detected — remove phone screen or printed photo.',
        temporalChangeScore: 0,
        glareFraction: maxGlare,
        moireRatio: avgMoire,
      );
    }
    if (avgMoire > maxMoireRatio) {
      return LivenessResult(
        isLive: false,
        reason: 'Screen moiré pattern detected — live student verification required.',
        temporalChangeScore: 0,
        glareFraction: maxGlare,
        moireRatio: avgMoire,
      );
    }
    if (frames.length < 2) {
      return LivenessResult(
        isLive: false,
        reason: 'Multiple live frames required to verify liveness.',
        temporalChangeScore: 0,
        glareFraction: maxGlare,
        moireRatio: avgMoire,
      );
    }

    double maxMad = 0.0;
    double meanMad = 0.0;
    double maxLandmarkDelta = 0.0;
    for (int i = 1; i < frames.length; i++) {
      final a = frames[i - 1];
      final b = frames[i];
      double madSum = 0.0;
      final n = a.alignedLumaDownsampled.length;
      for (int k = 0; k < n; k++) {
        madSum += (a.alignedLumaDownsampled[k] - b.alignedLumaDownsampled[k]).abs();
      }
      final mad = madSum / n;
      meanMad += mad;
      if (mad > maxMad) maxMad = mad;

      final eyeShift = sqrt(
        pow(a.eyeCenterX - b.eyeCenterX, 2) + pow(a.eyeCenterY - b.eyeCenterY, 2),
      );
      final noseRelativeShift = sqrt(
        pow((a.noseX - a.eyeCenterX) - (b.noseX - b.eyeCenterX), 2) +
            pow((a.noseY - a.eyeCenterY) - (b.noseY - b.eyeCenterY), 2),
      );
      final d = max(eyeShift, noseRelativeShift);
      if (d > maxLandmarkDelta) maxLandmarkDelta = d;
    }
    meanMad /= (frames.length - 1);

    if (maxMad < minTemporalMad && maxLandmarkDelta < minLandmarkDeltaPx) {
      return LivenessResult(
        isLive: false,
        reason: 'Static photo or frozen image detected — blink or move head slightly.',
        temporalChangeScore: meanMad,
        glareFraction: maxGlare,
        moireRatio: avgMoire,
      );
    }
    if (meanMad > maxTemporalMad) {
      return LivenessResult(
        isLive: false,
        reason: 'Excessive sudden scene change across frames — hold camera steady.',
        temporalChangeScore: meanMad,
        glareFraction: maxGlare,
        moireRatio: avgMoire,
      );
    }

    return LivenessResult(
      isLive: true,
      reason: 'Liveness check passed',
      temporalChangeScore: meanMad,
      glareFraction: maxGlare,
      moireRatio: avgMoire,
    );
  }
}

/// Requires N consecutive agreeing verified frame matches before accepting identity.
class ConsecutiveMatchTracker {
  final int requiredFrames;
  final List<({String studentUuid, Map<String, dynamic> student, double score, double margin})>
      _streak = [];

  ConsecutiveMatchTracker({this.requiredFrames = 3});

  int get currentCount => _streak.length;
  String? get currentCandidateUuid =>
      _streak.isEmpty ? null : _streak.last.studentUuid;

  void reset() => _streak.clear();

  /// Records one verified frame outcome. If [studentUuid] differs from the
  /// ongoing streak, resets streak to start fresh with this candidate.
  /// Returns the averaged score & student once [requiredFrames] is reached.
  ({Map<String, dynamic> student, double avgScore, double minMargin})? recordMatch({
    required String studentUuid,
    required Map<String, dynamic> student,
    required double score,
    required double margin,
  }) {
    if (_streak.isNotEmpty && _streak.first.studentUuid != studentUuid) {
      _streak.clear();
    }
    _streak.add((
      studentUuid: studentUuid,
      student: student,
      score: score,
      margin: margin,
    ));

    if (_streak.length >= requiredFrames) {
      final avgScore =
          _streak.map((e) => e.score).reduce((a, b) => a + b) / _streak.length;
      final minMargin = _streak.map((e) => e.margin).reduce(min);
      final confirmedStudent = Map<String, dynamic>.from(_streak.last.student)
        ..['matchScore'] = avgScore;
      _streak.clear();
      return (
        student: confirmedStudent,
        avgScore: avgScore,
        minMargin: minMargin,
      );
    }
    return null;
  }
}

/// Pre-normalized contiguous `Float32List` gallery for sub-millisecond
/// 1:N ArcFace matching across 5,000+ students (~25,000 templates) with zero
/// per-frame map conversion or vector normalization allocations.
class FastArcFaceGallery {
  static const int embeddingDim = 128;

  final List<Map<String, dynamic>> activeStudents;
  final Float32List normalizedVectors;
  final Int32List studentOffsets;
  final Int32List studentCounts;
  final int totalTemplateCount;
  final int needsReenrollmentCount;

  const FastArcFaceGallery({
    required this.activeStudents,
    required this.normalizedVectors,
    required this.studentOffsets,
    required this.studentCounts,
    required this.totalTemplateCount,
    required this.needsReenrollmentCount,
  });

  static final FastArcFaceGallery empty = FastArcFaceGallery(
    activeStudents: const [],
    normalizedVectors: Float32List(0),
    studentOffsets: Int32List(0),
    studentCounts: Int32List(0),
    totalTemplateCount: 0,
    needsReenrollmentCount: 0,
  );

  bool get isEmpty => activeStudents.isEmpty;
  int get arcFaceCandidateCount => activeStudents.length;

  static Float32List? tryNormalize128(List<num> raw) {
    if (raw.length != embeddingDim) return null;
    double sumSq = 0.0;
    final out = Float32List(embeddingDim);
    for (int i = 0; i < embeddingDim; i++) {
      final v = raw[i].toDouble();
      if (!v.isFinite) return null;
      out[i] = v;
      sumSq += v * v;
    }
    if (sumSq <= 1e-12) return null;
    final invNorm = 1.0 / sqrt(sumSq);
    for (int i = 0; i < embeddingDim; i++) {
      out[i] = out[i] * invNorm;
    }
    return out;
  }

  factory FastArcFaceGallery.fromMaps(Iterable<Map<String, dynamic>> candidates) {
    final dedupByUuid = <String, ({Map<String, dynamic> student, List<Float32List> vecs})>{};
    int needsReenrollCount = 0;
    int totalVecs = 0;

    for (final student in candidates) {
      if (student['is_active'] == false) continue;
      final uuid = (student['student_uuid'] ?? student['id'] ?? '').toString();
      if (uuid.isEmpty) continue;

      final vecs = <Float32List>[];
      final rawArc = student['arcface_embeddings'];
      if (rawArc is List) {
        for (final item in rawArc) {
          if (item is List && item.length == embeddingDim) {
            final norm = tryNormalize128(item.cast<num>());
            if (norm != null) vecs.add(norm);
          }
        }
      }
      if (vecs.isEmpty) {
        final rawSingle = student['embedding'];
        if (rawSingle is List && rawSingle.length == embeddingDim) {
          final norm = tryNormalize128(rawSingle.cast<num>());
          if (norm != null) vecs.add(norm);
        }
      }
      if (vecs.isEmpty) {
        needsReenrollCount++;
        continue;
      }

      final existing = dedupByUuid[uuid];
      if (existing == null) {
        dedupByUuid[uuid] = (student: Map<String, dynamic>.unmodifiable(student), vecs: vecs);
        totalVecs += vecs.length;
      } else {
        existing.vecs.addAll(vecs);
        totalVecs += vecs.length;
      }
    }

    if (dedupByUuid.isEmpty) {
      return FastArcFaceGallery(
        activeStudents: const [],
        normalizedVectors: Float32List(0),
        studentOffsets: Int32List(0),
        studentCounts: Int32List(0),
        totalTemplateCount: 0,
        needsReenrollmentCount: needsReenrollCount,
      );
    }

    final students = List<Map<String, dynamic>>.unmodifiable(
      dedupByUuid.values.map((e) => e.student),
    );
    final offsets = Int32List(students.length);
    final counts = Int32List(students.length);
    final flat = Float32List(totalVecs * embeddingDim);

    int cursor = 0;
    int sIdx = 0;
    for (final entry in dedupByUuid.values) {
      offsets[sIdx] = cursor;
      counts[sIdx] = entry.vecs.length;
      for (final vec in entry.vecs) {
        flat.setRange(cursor * embeddingDim, (cursor + 1) * embeddingDim, vec);
        cursor++;
      }
      sIdx++;
    }

    return FastArcFaceGallery(
      activeStudents: students,
      normalizedVectors: flat,
      studentOffsets: offsets,
      studentCounts: counts,
      totalTemplateCount: totalVecs,
      needsReenrollmentCount: needsReenrollCount,
    );
  }
}
