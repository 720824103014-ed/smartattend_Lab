import 'dart:async';
import 'dart:io';
import 'dart:isolate';
import 'dart:math';

import 'package:camera/camera.dart';
import 'package:face_detection_tflite/face_detection_tflite.dart' as face_tflite;
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart' show rootBundle;
import 'package:flutter_litert/flutter_litert.dart' as litert;
import 'package:hive_flutter/hive_flutter.dart';
import 'package:image/image.dart' as img;

import 'services/face_quality_and_liveness.dart';

export 'services/face_quality_and_liveness.dart';

enum MatchDecision { verified, ambiguous, unknown }

class FaceMatchResult {
  final MatchDecision decision;
  final Map<String, dynamic>? matchedStudent;
  final double bestScore;
  final double secondBestScore;
  final double margin;
  final String reason;
  final int arcFaceCandidateCount;
  final int needsReenrollmentCount;

  const FaceMatchResult({
    required this.decision,
    required this.matchedStudent,
    required this.bestScore,
    required this.secondBestScore,
    required this.margin,
    required this.reason,
    this.arcFaceCandidateCount = 0,
    this.needsReenrollmentCount = 0,
  });
}

class VerifiedArcFaceFrame {
  final List<double> embedding;
  final FaceQualityResult quality;
  final FrameLivenessFeatures livenessFeatures;
  final face_tflite.Face face;

  const VerifiedArcFaceFrame({
    required this.embedding,
    required this.quality,
    required this.livenessFeatures,
    required this.face,
  });
}

class FrameExtractionOutcome {
  final VerifiedArcFaceFrame? frame;
  final String? failureReason;
  final int faceCount;
  final bool isDecodeError;
  final double? frameMeanLuma;
  final bool lowLightEnhanced;

  const FrameExtractionOutcome({
    this.frame,
    this.failureReason,
    this.faceCount = 0,
    this.isDecodeError = false,
    this.frameMeanLuma,
    this.lowLightEnhanced = false,
  });

  bool get ok => frame != null && failureReason == null;
}

class FaceEmbeddingService {
  face_tflite.FaceDetector? _ownedDetector;
  litert.Interpreter? _arcFaceInterpreter;
  litert.XNNPackDelegate? _xnnpackDelegate;
  _ArcFaceWorkerClient? _arcFaceWorker;
  Future<void>? _arcFaceLoadFuture;

  static const int inputSize = 112;
  static const int embeddingSize = 192;
  static const int arcFaceEmbeddingSize = 128;
  static const String arcFaceModelAsset =
      'assets/models/arcface_mobilefacenet.tflite';
  static const String arcFaceModelVersion = 'ArcFace-MobileFaceNet-v1';

  // ==========================================================
  // LOAD MOBILEFACENET + ALIGNED FACE DETECTOR
  // ==========================================================

  Future<void> loadModel() async {
    if (_ownedDetector != null && _ownedDetector!.isReady) {
      return;
    }

    try {
      debugPrint('Loading aligned MobileFaceNet pipeline...');
      _ownedDetector = await face_tflite.FaceDetector.create(
        model: face_tflite.FaceDetectionModel.frontCamera,
        minFaceSize: 0.10,
      );
      debugPrint('Aligned MobileFaceNet pipeline loaded successfully');
    } catch (e, stackTrace) {
      debugPrint('FAILED TO LOAD MOBILEFACENET');
      debugPrint('Error: $e');
      debugPrint('StackTrace: $stackTrace');
      _ownedDetector = null;
      rethrow;
    }
  }

  // ==========================================================
  // GENERATE ALIGNED FACE EMBEDDING (192-D)
  // ==========================================================

  Future<List<double>?> getEmbedding(
    String imagePath, {
    face_tflite.FaceDetector? detector,
  }) async {
    try {
      face_tflite.FaceDetector? activeDetector = detector;
      if (activeDetector == null || !activeDetector.isReady) {
        await loadModel();
        activeDetector = _ownedDetector;
      }

      if (activeDetector == null || !activeDetector.isReady) {
        throw Exception('FaceDetector is not initialized');
      }

      final bytes = await File(imagePath).readAsBytes();
      final faces = await activeDetector.detectFacesFromBytes(
        bytes,
        mode: face_tflite.FaceDetectionMode.standard,
      );

      if (faces.isEmpty) {
        debugPrint('No face detected in captured image for embedding.');
        return null;
      }
      if (faces.length > 1) {
        debugPrint('Multiple faces (${faces.length}) detected in captured image.');
        return null;
      }

      final Float32List rawEmbedding = await activeDetector.getFaceEmbedding(
        faces.first,
        bytes,
      );

      final embedding = rawEmbedding.map((v) => v.toDouble()).toList();
      if (embedding.length != embeddingSize) {
        throw Exception('Unexpected embedding dimension: ${embedding.length}');
      }

      final normalized = _normalizeEmbedding(embedding);
      debugPrint('Aligned 192-d face embedding generated successfully');
      return normalized;
    } catch (e, stackTrace) {
      debugPrint('========================================');
      debugPrint('MOBILEFACENET EMBEDDING ERROR');
      debugPrint('Error: $e');
      debugPrint('StackTrace: $stackTrace');
      debugPrint('========================================');
      return null;
    }
  }

  // ==========================================================
  // NORMALIZE FACE EMBEDDING
  // ==========================================================

  List<double> _normalizeEmbedding(List<double> embedding) {
    double sum = 0.0;

    for (final value in embedding) {
      sum += value * value;
    }

    final norm = sqrt(sum);

    if (norm == 0) {
      return embedding;
    }

    return embedding.map((value) => value / norm).toList();
  }

  // ==========================================================
  // COSINE SIMILARITY
  // ==========================================================

  double cosineSimilarity(List<double> a, List<double> b) {
    if (a.length != b.length) {
      return -1.0;
    }

    double dot = 0.0;
    double normA = 0.0;
    double normB = 0.0;

    for (int i = 0; i < a.length; i++) {
      dot += a[i] * b[i];

      normA += a[i] * a[i];

      normB += b[i] * b[i];
    }

    if (normA == 0 || normB == 0) {
      return 0.0;
    }

    return dot / (sqrt(normA) * sqrt(normB));
  }

  // ==========================================================
  // FIND BEST STUDENT MATCH
  // ==========================================================

  Future<Map<String, dynamic>?> findBestMatch(String liveImagePath) async {
    try {
      // ======================================================
      // LOAD MODEL
      // ======================================================

      await loadModel();

      // ======================================================
      // GENERATE LIVE EMBEDDING
      // ======================================================

      final liveEmbedding = await getEmbedding(liveImagePath);

      if (liveEmbedding == null) {
        debugPrint('Could not generate live face embedding');

        return null;
      }

      // ======================================================
      // OPEN STUDENT DATABASE
      // ======================================================

      final studentBox = Hive.box('students');

      double bestScore = -1.0;

      Map<String, dynamic>? bestStudent;

      // ======================================================
      // MATCHING THRESHOLD
      // ======================================================

      const double threshold = 0.83;

      // ======================================================
      // COMPARE WITH ALL ENROLLED STUDENTS
      // ======================================================

      for (final value in studentBox.values) {
        if (value is! Map) {
          continue;
        }

        final student = Map<String, dynamic>.from(value);

        // ----------------------------------------------------
        // Skip students without embeddings
        // ----------------------------------------------------

        if (student['embedding'] == null) {
          debugPrint(
            'Skipping ${student['name']} '
            '- no embedding',
          );

          continue;
        }

        // ----------------------------------------------------
        // Convert stored embedding safely
        // ----------------------------------------------------

        final rawEmbedding = student['embedding'];

        if (rawEmbedding is! List) {
          debugPrint(
            'Skipping ${student['name']} '
            '- invalid embedding',
          );

          continue;
        }

        final storedEmbedding = rawEmbedding
            .map((value) => (value as num).toDouble())
            .toList();

        // ----------------------------------------------------
        // Make sure dimensions match
        // ----------------------------------------------------

        if (storedEmbedding.length != liveEmbedding.length) {
          debugPrint(
            'Skipping ${student['name']} '
            '- embedding size mismatch',
          );

          continue;
        }

        // ----------------------------------------------------
        // COSINE SIMILARITY
        // ----------------------------------------------------

        final score = cosineSimilarity(liveEmbedding, storedEmbedding);

        debugPrint(
          'Student: ${student['name']} '
          '| Score: $score',
        );

        // ----------------------------------------------------
        // KEEP BEST MATCH
        // ----------------------------------------------------

        if (score > bestScore) {
          bestScore = score;

          bestStudent = student;
        }
      }

      // ======================================================
      // CHECK THRESHOLD
      // ======================================================

      if (bestStudent != null && bestScore > threshold) {
        bestStudent['matchScore'] = bestScore;

        debugPrint(
          'MATCH FOUND: '
          '${bestStudent['name']}',
        );

        debugPrint('MATCH SCORE: $bestScore');

        return bestStudent;
      }

      // ======================================================
      // NO MATCH
      // ======================================================

      debugPrint('No matching student found');

      debugPrint('Best score: $bestScore');

      return null;
    } catch (e, stackTrace) {
      debugPrint('========================================');

      debugPrint('FACE MATCHING ERROR');

      debugPrint('Error: $e');

      debugPrint('StackTrace: $stackTrace');

      debugPrint('========================================');

      return null;
    }
  }

  // ==========================================================
  // ARCFACE MOBILENET (112x112 -> 128-D) VIA LITERT + WORKER ISOLATE
  // ==========================================================

  static (litert.Interpreter, litert.XNNPackDelegate?) _createArcFaceInterpreter(
    Uint8List modelBytes,
  ) {
    litert.XNNPackDelegate? delegate;
    try {
      final xnnOpts = litert.XNNPackDelegateOptions(numThreads: 4);
      try {
        delegate = litert.XNNPackDelegate(options: xnnOpts);
      } finally {
        xnnOpts.delete();
      }
      final opts = litert.InterpreterOptions()
        ..threads = 4
        ..addDelegate(delegate);
      try {
        final interp = litert.Interpreter.fromBuffer(modelBytes, options: opts);
        interp.allocateTensors();
        return (interp, delegate);
      } finally {
        opts.delete();
      }
    } catch (_) {
      try {
        delegate?.delete();
      } catch (_) {}
      final fallbackOpts = litert.InterpreterOptions()..threads = 4;
      try {
        final interp = litert.Interpreter.fromBuffer(
          modelBytes,
          options: fallbackOpts,
        );
        interp.allocateTensors();
        return (interp, null);
      } finally {
        fallbackOpts.delete();
      }
    }
  }

  Future<void> loadArcFaceModel({String? modelFilePath}) async {
    if (_arcFaceInterpreter != null && _arcFaceWorker != null) return;
    if (_arcFaceLoadFuture != null) {
      await _arcFaceLoadFuture;
      return;
    }

    final future = () async {
      final Uint8List modelBytes;
      if (modelFilePath != null) {
        modelBytes = await File(modelFilePath).readAsBytes();
      } else {
        final data = await rootBundle.load(arcFaceModelAsset);
        modelBytes = data.buffer.asUint8List();
      }

      if (_arcFaceInterpreter == null) {
        final created = _createArcFaceInterpreter(modelBytes);
        _arcFaceInterpreter = created.$1;
        _xnnpackDelegate = created.$2;
      }

      _arcFaceWorker ??= await _ArcFaceWorkerClient.spawn(modelBytes);
      debugPrint(
        'ArcFace MobileFaceNet loaded ($arcFaceModelVersion, xnnpack=${_xnnpackDelegate != null}, worker=isolate)',
      );
    }();

    _arcFaceLoadFuture = future;
    try {
      await future;
    } finally {
      _arcFaceLoadFuture = null;
    }
  }

  /// Extracts a normalized 128-d ArcFace embedding from an image file using the
  /// exact canonical EXIF-baked RGB pipeline shared by Windows & Android.
  Future<List<double>?> getArcFaceEmbedding(
    String imagePath, {
    face_tflite.Face? face,
    face_tflite.FaceDetector? detector,
    String? modelFilePath,
  }) async {
    try {
      await loadArcFaceModel(modelFilePath: modelFilePath);

      final rawBytes = await File(imagePath).readAsBytes();
      if (rawBytes.isEmpty) {
        FacePreprocessor.logCaptureDiagnostics(
          stage: 'getArcFaceEmbedding',
          filePath: imagePath,
          bytes: rawBytes,
          note: 'empty-file',
        );
        return null;
      }
      final canonical = FacePreprocessor.canonicalizeImageBytes(
        rawBytes,
        sourceLabel: 'getArcFaceEmbedding',
        filePath: imagePath,
      );
      if (canonical == null || canonical.bgrBytes.isEmpty) {
        debugPrint('ArcFace: unable to decode image at $imagePath');
        return null;
      }

      var targetFace = face;
      if (targetFace == null) {
        var activeDetector = detector ?? _ownedDetector;
        if (activeDetector == null) {
          await loadModel();
          activeDetector = _ownedDetector;
        }
        if (activeDetector == null) {
          debugPrint('ArcFace: face detector not available');
          return null;
        }
        final detectionInput =
            FacePreprocessor.buildDetectionBgrMaybeEnhanced(canonical);
        final faces = await activeDetector.detectFacesFromMatBytes(
          detectionInput.bgrBytes,
          width: canonical.width,
          height: canonical.height,
          matType: 16,
          mode: face_tflite.FaceDetectionMode.fast,
        );
        if (faces.length != 1) {
          debugPrint('ArcFace: expected 1 face, found ${faces.length}');
          return null;
        }
        targetFace = faces.first;
      }

      return getArcFaceEmbeddingFromImage(canonical.uprightRgb, face: targetFace);
    } catch (e, stackTrace) {
      debugPrint('ArcFace getArcFaceEmbedding error: $e\n$stackTrace');
      return null;
    }
  }

  /// Runs the identical single-frame preprocessing, quality check,
  /// single-frame liveness check, alignment, and 128-d ArcFace inference
  /// on a canonicalized [CanonicalFrame] (from bytes or live CameraImage).
  Future<FrameExtractionOutcome> processCanonicalFrame(
    CanonicalFrame canonical, {
    required face_tflite.FaceDetector detector,
    FaceQualityConfig qualityConfig = FaceQualityConfig.standard,
    LivenessConfig livenessConfig = LivenessConfig.standard,
    bool checkSingleFrameSpoof = true,
    String? sourceLabel,
  }) async {
    await loadArcFaceModel();

    final detectionInput =
        FacePreprocessor.buildDetectionBgrMaybeEnhanced(canonical);
    final bgrBytes = detectionInput.bgrBytes;
    if (bgrBytes.isEmpty) {
      FacePreprocessor.logCaptureDiagnostics(
        stage: sourceLabel ?? 'processCanonicalFrame',
        bytes: bgrBytes,
        note: 'empty-bgr-bytes',
      );
      return const FrameExtractionOutcome(
        failureReason: 'Empty camera frame — retrying...',
        faceCount: 0,
        isDecodeError: true,
      );
    }

    final List<face_tflite.Face> faces;
    try {
      faces = await detector.detectFacesFromMatBytes(
        bgrBytes,
        width: canonical.width,
        height: canonical.height,
        matType: 16,
        mode: face_tflite.FaceDetectionMode.fast,
      );
    } on FormatException catch (e) {
      FacePreprocessor.logCaptureDiagnostics(
        stage: sourceLabel ?? 'processCanonicalFrame',
        bytes: bgrBytes,
        note: 'FormatException:${e.message}',
      );
      return FrameExtractionOutcome(
        failureReason: 'Unable to read camera frame — retrying...',
        faceCount: 0,
        isDecodeError: true,
        frameMeanLuma: detectionInput.meanLuma,
        lowLightEnhanced: detectionInput.applied,
      );
    } catch (e) {
      FacePreprocessor.logCaptureDiagnostics(
        stage: sourceLabel ?? 'processCanonicalFrame',
        bytes: bgrBytes,
        note: 'detectFacesFromMatBytes-error:$e',
      );
      return FrameExtractionOutcome(
        failureReason: 'Unable to read camera frame — retrying...',
        faceCount: 0,
        isDecodeError: true,
        frameMeanLuma: detectionInput.meanLuma,
        lowLightEnhanced: detectionInput.applied,
      );
    }
    if (faces.isEmpty) {
      return FrameExtractionOutcome(
        failureReason: detectionInput.applied
            ? 'Low light — turn on Flash/Torch or move closer to light.'
            : 'No face detected — look straight at camera.',
        faceCount: 0,
        frameMeanLuma: detectionInput.meanLuma,
        lowLightEnhanced: detectionInput.applied,
      );
    }
    if (faces.length > 1) {
      return FrameExtractionOutcome(
        failureReason:
            '${faces.length} faces detected — only 1 student allowed in frame.',
        faceCount: faces.length,
        frameMeanLuma: detectionInput.meanLuma,
        lowLightEnhanced: detectionInput.applied,
      );
    }

    final face = faces.first;
    final worker = _arcFaceWorker;
    if (worker != null) {
      final res = await worker.extractFrame(
        rgbBytes: canonical.rgbBytes,
        width: canonical.width,
        height: canonical.height,
        face: face,
        qualityConfig: qualityConfig,
        livenessConfig: livenessConfig,
        checkSingleFrameSpoof: checkSingleFrameSpoof,
      );
      return FrameExtractionOutcome(
        frame: res.frame,
        failureReason: res.failureReason,
        faceCount: res.faceCount,
        isDecodeError: res.isDecodeError,
        frameMeanLuma: detectionInput.meanLuma,
        lowLightEnhanced: detectionInput.applied,
      );
    }

    final aligned112 = alignFace112(canonical.uprightRgb, face);
    final quality = FacePreprocessor.evaluateFaceQuality(
      uprightRgb: canonical.uprightRgb,
      face: face,
      aligned112: aligned112,
      config: qualityConfig,
    );
    if (!quality.passed) {
      return FrameExtractionOutcome(
        failureReason: quality.failureReason ?? 'Face quality check failed.',
        faceCount: 1,
      );
    }

    final liveness = LivenessChecker.extractFeatures(
      aligned112: aligned112,
      face: face,
    );
    if (checkSingleFrameSpoof) {
      final artifactRes = LivenessChecker.verifySingleFrameArtifacts(
        liveness,
        maxGlareFraction: livenessConfig.maxGlareFraction,
        maxMoireRatio: livenessConfig.maxMoireRatio,
      );
      if (!artifactRes.isLive) {
        return FrameExtractionOutcome(
          failureReason: artifactRes.reason,
          faceCount: 1,
        );
      }
    }

    final tensors = buildArcFaceNchwPair(aligned112);
    final emb = getArcFaceEmbeddingFromNchw(tensors.$1, tensors.$2);
    return FrameExtractionOutcome(
      frame: VerifiedArcFaceFrame(
        embedding: emb,
        quality: quality,
        livenessFeatures: liveness,
        face: face,
      ),
      faceCount: 1,
    );
  }

  /// Convenience wrapper for live `CameraImage` streams (Android YUV420 / desktop BGRA8888).
  Future<FrameExtractionOutcome> processCameraImageFrame(
    CameraImage image, {
    required int rotationDegrees,
    required face_tflite.FaceDetector detector,
    FaceQualityConfig qualityConfig = FaceQualityConfig.standard,
    LivenessConfig livenessConfig = LivenessConfig.standard,
    String? sourceLabel,
  }) async {
    final canonical = FacePreprocessor.canonicalizeCameraImage(
      image,
      rotationDegrees: rotationDegrees,
      sourceLabel: sourceLabel ?? 'processCameraImageFrame',
    );
    if (canonical == null || canonical.bgrBytes.isEmpty) {
      return const FrameExtractionOutcome(
        failureReason: 'Unable to read camera frame — retrying...',
        faceCount: 0,
        isDecodeError: true,
      );
    }
    return processCanonicalFrame(
      canonical,
      detector: detector,
      qualityConfig: qualityConfig,
      livenessConfig: livenessConfig,
      sourceLabel: sourceLabel ?? 'processCameraImageFrame',
    );
  }

  /// Extracts a normalized 128-d ArcFace embedding from a decoded [img.Image].
  List<double>? getArcFaceEmbeddingFromImage(
    img.Image decodedImage, {
    face_tflite.Face? face,
  }) {
    if (_arcFaceInterpreter == null) {
      throw StateError('ArcFace interpreter not loaded. Call loadArcFaceModel() first.');
    }

    final img.Image aligned = face != null
        ? alignFace112(decodedImage, face)
        : img.copyResize(
            decodedImage,
            width: inputSize,
            height: inputSize,
            interpolation: img.Interpolation.linear,
          );

    final tensors = buildArcFaceNchwPair(aligned);
    return getArcFaceEmbeddingFromNchw(tensors.$1, tensors.$2);
  }

  /// Aligns a face to 112x112 using InsightFace/ArcFace 2-eye similarity transform
  /// (delegated to shared [FacePreprocessor.alignFace112]).
  static img.Image alignFace112(img.Image src, face_tflite.Face face) =>
      FacePreprocessor.alignFace112(src, face);

  /// Builds NCHW [1, 3, 112, 112] float32 tensors in [0.0, 1.0] RGB
  /// for original and horizontally flipped TTA inputs.
  static (Float32List, Float32List) buildArcFaceNchwPair(img.Image aligned112) {
    const int planeSize = inputSize * inputSize;
    final orig = Float32List(3 * planeSize);
    final flip = Float32List(3 * planeSize);

    for (int y = 0; y < inputSize; y++) {
      final rowOffset = y * inputSize;
      for (int x = 0; x < inputSize; x++) {
        final px = aligned112.getPixel(x, y);
        final r = px.r / 255.0;
        final g = px.g / 255.0;
        final b = px.b / 255.0;

        final idx = rowOffset + x;
        orig[idx] = r;
        orig[planeSize + idx] = g;
        orig[2 * planeSize + idx] = b;

        final flipIdx = rowOffset + (inputSize - 1 - x);
        flip[flipIdx] = r;
        flip[planeSize + flipIdx] = g;
        flip[2 * planeSize + flipIdx] = b;
      }
    }
    return (orig, flip);
  }

  /// Runs LiteRT inference on [1, 3, 112, 112] NCHW pair (original + horizontal flip)
  /// and returns an L2-normalized 128-d embedding.
  List<double> getArcFaceEmbeddingFromNchw(
    Float32List nchwOriginal,
    Float32List nchwFlipped,
  ) {
    final interp = _arcFaceInterpreter;
    if (interp == null) {
      throw StateError('ArcFace interpreter not loaded.');
    }

    final in0 = nchwOriginal.reshape([1, 3, inputSize, inputSize]);
    final in1 = nchwFlipped.reshape([1, 3, inputSize, inputSize]);
    final outBuffer = List.generate(
      2,
      (_) => List<double>.filled(arcFaceEmbeddingSize, 0.0),
    );

    interp.runForMultipleInputs([in0, in1], {0: outBuffer});

    final combined = List<double>.filled(arcFaceEmbeddingSize, 0.0);
    for (int i = 0; i < arcFaceEmbeddingSize; i++) {
      combined[i] = 0.5 * (outBuffer[0][i] + outBuffer[1][i]);
    }
    return l2Normalize(combined);
  }

  static List<double> l2Normalize(List<double> raw) {
    double sumSq = 0.0;
    for (final v in raw) {
      sumSq += v * v;
    }
    final norm = sqrt(sumSq);
    if (norm <= 0.0) return List<double>.from(raw);
    return raw.map((v) => v / norm).toList(growable: false);
  }

  /// Basic bounding/landmark quality gate kept compatible for lightweight checks;
  /// full pixel-level blur/darkness/pose/occlusion checks are in
  /// [FacePreprocessor.evaluateFaceQuality].
  static String? validateFaceQuality(
    face_tflite.Face face, {
    required int imageWidth,
    required int imageHeight,
  }) {
    final leftEye = face.landmarks.leftEye;
    final rightEye = face.landmarks.rightEye;
    if (leftEye == null || rightEye == null) {
      return 'Eyes not clearly visible — look straight at the camera.';
    }
    if (face.landmarks.noseTip == null || face.landmarks.mouth == null) {
      return 'Face partially covered — uncover nose/mouth and look straight.';
    }
    final box = face.boundingBox;
    if (box.width < imageWidth * 0.15 || box.height < imageHeight * 0.15) {
      return 'Face too far away — move closer to the camera.';
    }
    final dx = rightEye.x - leftEye.x;
    final dy = rightEye.y - leftEye.y;
    final eyeDist = sqrt(dx * dx + dy * dy);
    if (eyeDist < 26.0) {
      return 'Face resolution too low — move closer.';
    }
    return null;
  }

  /// High-speed 1:N matcher against a pre-normalized contiguous [FastArcFaceGallery]
  /// (`Float32List` dot products, zero per-frame Map conversions or `sqrt` calls).
  FaceMatchResult matchEmbeddingFast({
    required List<double> liveEmbedding,
    required FastArcFaceGallery gallery,
    double verifiedThreshold = 0.83,
    double singleCandidateThreshold = 0.87,
    double ambiguousFloor = 0.48,
    double minMargin = 0.10,
  }) {
    if (liveEmbedding.length != arcFaceEmbeddingSize) {
      return const FaceMatchResult(
        decision: MatchDecision.unknown,
        matchedStudent: null,
        bestScore: -1.0,
        secondBestScore: -1.0,
        margin: 0.0,
        reason: 'Live embedding is not ArcFace 128-d.',
      );
    }

    if (gallery.isEmpty) {
      return FaceMatchResult(
        decision: MatchDecision.unknown,
        matchedStudent: null,
        bestScore: -1.0,
        secondBestScore: -1.0,
        margin: 0.0,
        arcFaceCandidateCount: 0,
        needsReenrollmentCount: gallery.needsReenrollmentCount,
        reason: gallery.needsReenrollmentCount > 0
            ? 'No ArcFace 128-d templates synced (${gallery.needsReenrollmentCount} students need ArcFace re-enrolment). Use Manual verification.'
            : 'No registered ArcFace 128-d face templates available.',
      );
    }

    double sumSq = 0.0;
    for (int i = 0; i < arcFaceEmbeddingSize; i++) {
      final v = liveEmbedding[i];
      sumSq += v * v;
    }
    if (sumSq <= 1e-12) {
      return const FaceMatchResult(
        decision: MatchDecision.unknown,
        matchedStudent: null,
        bestScore: -1.0,
        secondBestScore: -1.0,
        margin: 0.0,
        reason: 'Live face embedding has zero magnitude.',
      );
    }
    final invNorm = 1.0 / sqrt(sumSq);
    final live = Float32List(arcFaceEmbeddingSize);
    for (int i = 0; i < arcFaceEmbeddingSize; i++) {
      live[i] = liveEmbedding[i] * invNorm;
    }

    final flat = gallery.normalizedVectors;
    final offsets = gallery.studentOffsets;
    final counts = gallery.studentCounts;
    final studentCount = gallery.activeStudents.length;

    int bestIdx = -1;
    double bestScore = -2.0;
    double secondBestScore = -2.0;

    for (int s = 0; s < studentCount; s++) {
      final startTpl = offsets[s];
      final countTpl = counts[s];
      double top1 = -2.0;
      double top2 = -2.0;

      for (int t = 0; t < countTpl; t++) {
        final base = (startTpl + t) * arcFaceEmbeddingSize;
        double dot = 0.0;
        for (int k = 0; k < arcFaceEmbeddingSize; k++) {
          dot += live[k] * flat[base + k];
        }
        if (dot > top1) {
          top2 = top1;
          top1 = dot;
        } else if (dot > top2) {
          top2 = dot;
        }
      }

      final double studentScore =
          countTpl >= 2 ? (0.70 * top1 + 0.30 * top2) : top1;

      if (studentScore > bestScore) {
        secondBestScore = bestScore;
        bestScore = studentScore;
        bestIdx = s;
      } else if (studentScore > secondBestScore) {
        secondBestScore = studentScore;
      }
    }

    final effectiveSecond = studentCount > 1 ? secondBestScore : -1.0;
    final margin = studentCount > 1 ? (bestScore - effectiveSecond) : bestScore;
    final requiredThreshold =
        studentCount == 1 ? singleCandidateThreshold : verifiedThreshold;

    if (bestScore >= requiredThreshold) {
      if (studentCount > 1 && margin < minMargin) {
        return FaceMatchResult(
          decision: MatchDecision.ambiguous,
          matchedStudent: null,
          bestScore: bestScore,
          secondBestScore: effectiveSecond,
          margin: margin,
          arcFaceCandidateCount: studentCount,
          needsReenrollmentCount: gallery.needsReenrollmentCount,
          reason:
              'Ambiguous match (lead ${(margin * 100).toStringAsFixed(1)}% < ${(minMargin * 100).toStringAsFixed(1)}%). Hold steady or use Manual verification.',
        );
      }
      return FaceMatchResult(
        decision: MatchDecision.verified,
        matchedStudent: Map<String, dynamic>.from(gallery.activeStudents[bestIdx])
          ..['matchScore'] = bestScore,
        bestScore: bestScore,
        secondBestScore: effectiveSecond,
        margin: margin,
        arcFaceCandidateCount: studentCount,
        needsReenrollmentCount: gallery.needsReenrollmentCount,
        reason: 'Verified (${(bestScore * 100).toStringAsFixed(1)}%)',
      );
    }

    if (bestScore >= ambiguousFloor) {
      return FaceMatchResult(
        decision: MatchDecision.ambiguous,
        matchedStudent: null,
        bestScore: bestScore,
        secondBestScore: effectiveSecond,
        margin: margin,
        arcFaceCandidateCount: studentCount,
        needsReenrollmentCount: gallery.needsReenrollmentCount,
        reason:
            'Uncertain match (${(bestScore * 100).toStringAsFixed(1)}% < ${(requiredThreshold * 100).toStringAsFixed(0)}%). Retry or verify manually.',
      );
    }

    return FaceMatchResult(
      decision: MatchDecision.unknown,
      matchedStudent: null,
      bestScore: bestScore,
      secondBestScore: effectiveSecond,
      margin: margin,
      arcFaceCandidateCount: studentCount,
      needsReenrollmentCount: gallery.needsReenrollmentCount,
      reason:
          'No confident ArcFace match (${(bestScore * 100).toStringAsFixed(1)}%). Nothing marked — use Manual verification if student is enrolled.',
    );
  }

  /// ArcFace-only (128-d) three-outcome identity matcher (Verified / Ambiguous / Unknown).
  /// Legacy 192-d vectors are intentionally ignored for recognition without
  /// deleting historical data. Scores each active student across their 128-d
  /// templates (using weighted top-2 when >=2 templates exist to suppress
  /// single-template outliers) and enforces both threshold and clear margin
  /// over the second-best student.
  FaceMatchResult matchEmbedding3Outcome({
    required List<double> liveEmbedding,
    required Iterable<Map<String, dynamic>> candidates,
    double verifiedThreshold = 0.83,
    double singleCandidateThreshold = 0.87,
    double ambiguousFloor = 0.48,
    double minMargin = 0.10,
  }) {
    if (liveEmbedding.length != arcFaceEmbeddingSize) {
      return const FaceMatchResult(
        decision: MatchDecision.unknown,
        matchedStudent: null,
        bestScore: -1.0,
        secondBestScore: -1.0,
        margin: 0.0,
        reason: 'Live embedding is not ArcFace 128-d.',
      );
    }

    final bestPerStudent =
        <String, ({Map<String, dynamic> student, double score})>{};
    int needsReenrollCount = 0;

    for (final student in candidates) {
      if (student['is_active'] == false) continue;
      final uuid = (student['student_uuid'] ?? student['id'] ?? '').toString();
      if (uuid.isEmpty) continue;

      final candidateVecs = <List<double>>[];
      final rawArc = student['arcface_embeddings'];
      if (rawArc is List) {
        for (final item in rawArc) {
          if (item is List && item.length == arcFaceEmbeddingSize) {
            candidateVecs
                .add(l2Normalize(item.map((e) => (e as num).toDouble()).toList()));
          }
        }
      }
      if (candidateVecs.isEmpty) {
        final rawSingle = student['embedding'];
        if (rawSingle is List && rawSingle.length == arcFaceEmbeddingSize) {
          candidateVecs
              .add(l2Normalize(rawSingle.map((e) => (e as num).toDouble()).toList()));
        }
      }
      if (candidateVecs.isEmpty) {
        needsReenrollCount++;
        continue;
      }

      final scores = candidateVecs
          .map((vec) => cosineSimilarity(liveEmbedding, vec))
          .toList()
        ..sort((a, b) => b.compareTo(a));

      // Top-2 blend suppresses outlier template false positives while preserving recall.
      final double studentScore = scores.length >= 2
          ? (0.70 * scores[0] + 0.30 * scores[1])
          : scores[0];

      final prev = bestPerStudent[uuid];
      if (prev == null || studentScore > prev.score) {
        bestPerStudent[uuid] = (student: student, score: studentScore);
      }
    }

    if (bestPerStudent.isEmpty) {
      return FaceMatchResult(
        decision: MatchDecision.unknown,
        matchedStudent: null,
        bestScore: -1.0,
        secondBestScore: -1.0,
        margin: 0.0,
        arcFaceCandidateCount: 0,
        needsReenrollmentCount: needsReenrollCount,
        reason: needsReenrollCount > 0
            ? 'No ArcFace 128-d templates synced ($needsReenrollCount students need ArcFace re-enrolment). Use Manual verification.'
            : 'No registered ArcFace 128-d face templates available.',
      );
    }

    final ranked = bestPerStudent.values.toList()
      ..sort((a, b) => b.score.compareTo(a.score));

    final best = ranked[0];
    final secondBestScore = ranked.length > 1 ? ranked[1].score : -1.0;
    final margin =
        ranked.length > 1 ? (best.score - secondBestScore) : best.score;
    final requiredThreshold =
        ranked.length == 1 ? singleCandidateThreshold : verifiedThreshold;

    if (best.score >= requiredThreshold) {
      if (ranked.length > 1 && margin < minMargin) {
        return FaceMatchResult(
          decision: MatchDecision.ambiguous,
          matchedStudent: null,
          bestScore: best.score,
          secondBestScore: secondBestScore,
          margin: margin,
          arcFaceCandidateCount: ranked.length,
          needsReenrollmentCount: needsReenrollCount,
          reason:
              'Ambiguous match (lead ${(margin * 100).toStringAsFixed(1)}% < ${(minMargin * 100).toStringAsFixed(1)}%). Hold steady or use Manual verification.',
        );
      }
      return FaceMatchResult(
        decision: MatchDecision.verified,
        matchedStudent: Map<String, dynamic>.from(best.student)
          ..['matchScore'] = best.score,
        bestScore: best.score,
        secondBestScore: secondBestScore,
        margin: margin,
        arcFaceCandidateCount: ranked.length,
        needsReenrollmentCount: needsReenrollCount,
        reason: 'Verified (${(best.score * 100).toStringAsFixed(1)}%)',
      );
    }

    if (best.score >= ambiguousFloor) {
      return FaceMatchResult(
        decision: MatchDecision.ambiguous,
        matchedStudent: null,
        bestScore: best.score,
        secondBestScore: secondBestScore,
        margin: margin,
        arcFaceCandidateCount: ranked.length,
        needsReenrollmentCount: needsReenrollCount,
        reason:
            'Uncertain match (${(best.score * 100).toStringAsFixed(1)}% < ${(requiredThreshold * 100).toStringAsFixed(0)}%). Retry or verify manually.',
      );
    }

    return FaceMatchResult(
      decision: MatchDecision.unknown,
      matchedStudent: null,
      bestScore: best.score,
      secondBestScore: secondBestScore,
      margin: margin,
      arcFaceCandidateCount: ranked.length,
      needsReenrollmentCount: needsReenrollCount,
      reason:
          'No confident ArcFace match (${(best.score * 100).toStringAsFixed(1)}%). Nothing marked — use Manual verification if student is enrolled.',
    );
  }

  // ==========================================================
  // CLOSE MODEL
  // ==========================================================

  void close() {
    debugPrint('Closing aligned MobileFaceNet detector');
    _ownedDetector?.dispose();
    _ownedDetector = null;
    _arcFaceWorker?.dispose();
    _arcFaceWorker = null;
    _arcFaceInterpreter?.close();
    _arcFaceInterpreter = null;
    _xnnpackDelegate?.delete();
    _xnnpackDelegate = null;
  }
}

class _ArcFaceWorkerClient {
  final SendPort _sendPort;
  final ReceivePort _receivePort;
  final Isolate _isolate;
  final Map<int, Completer<Map<String, dynamic>>> _pending = {};
  int _nextId = 1;
  bool _disposed = false;

  _ArcFaceWorkerClient._(this._sendPort, this._receivePort, this._isolate) {
    _receivePort.listen(_onMessage);
  }

  static Future<_ArcFaceWorkerClient> spawn(Uint8List modelBytes) async {
    final initPort = ReceivePort();
    final isolate = await Isolate.spawn(
      _workerEntry,
      {
        'replyPort': initPort.sendPort,
        'modelBytes': TransferableTypedData.fromList([modelBytes]),
      },
      debugName: 'ArcFaceWorkerIsolate',
    );
    final SendPort workerPort = await initPort.first as SendPort;
    initPort.close();
    final rpcPort = ReceivePort();
    workerPort.send({'op': 'bind', 'replyPort': rpcPort.sendPort});
    return _ArcFaceWorkerClient._(workerPort, rpcPort, isolate);
  }

  void _onMessage(dynamic msg) {
    if (msg is! Map) return;
    final id = msg['id'] as int?;
    if (id == null) return;
    final completer = _pending.remove(id);
    if (completer != null && !completer.isCompleted) {
      completer.complete(Map<String, dynamic>.from(msg));
    }
  }

  Future<FrameExtractionOutcome> extractFrame({
    required Uint8List rgbBytes,
    required int width,
    required int height,
    required face_tflite.Face face,
    required FaceQualityConfig qualityConfig,
    required LivenessConfig livenessConfig,
    required bool checkSingleFrameSpoof,
  }) async {
    if (_disposed) {
      return const FrameExtractionOutcome(
        failureReason: 'Face worker disposed.',
        faceCount: 1,
      );
    }
    final id = _nextId++;
    final completer = Completer<Map<String, dynamic>>();
    _pending[id] = completer;

    final box = face.boundingBox;
    final le = face.landmarks.leftEye;
    final re = face.landmarks.rightEye;
    final nose = face.landmarks.noseTip;
    final mouth = face.landmarks.mouth;
    final coords = Float64List.fromList([
      box.left,
      box.top,
      box.right,
      box.bottom,
      le?.x ?? double.nan,
      le?.y ?? double.nan,
      re?.x ?? double.nan,
      re?.y ?? double.nan,
      nose?.x ?? double.nan,
      nose?.y ?? double.nan,
      mouth?.x ?? double.nan,
      mouth?.y ?? double.nan,
    ]);

    _sendPort.send({
      'id': id,
      'op': 'extract',
      'rgb': TransferableTypedData.fromList([rgbBytes]),
      'w': width,
      'h': height,
      'coords': coords,
      'quality': qualityConfig.toMap(),
      'maxGlare': livenessConfig.maxGlareFraction,
      'maxMoire': livenessConfig.maxMoireRatio,
      'checkSpoof': checkSingleFrameSpoof,
    });

    final res = await completer.future;
    if (res['ok'] != true) {
      return FrameExtractionOutcome(
        failureReason: res['failureReason']?.toString() ?? 'Quality check failed.',
        faceCount: 1,
      );
    }

    final qualityMap = Map<String, dynamic>.from(res['quality'] as Map);
    final quality = FaceQualityResult(
      passed: true,
      sharpnessLaplacianVar: (qualityMap['sharpness'] as num).toDouble(),
      meanLuma: (qualityMap['meanLuma'] as num).toDouble(),
      lumaStdDev: (qualityMap['lumaStdDev'] as num).toDouble(),
      eyeDistancePx: (qualityMap['eyeDist'] as num).toDouble(),
      rollDegrees: (qualityMap['roll'] as num).toDouble(),
      yawRatio: (qualityMap['yaw'] as num).toDouble(),
      eyeBandStdDev: (qualityMap['eyeStd'] as num).toDouble(),
      lowerFaceStdDev: (qualityMap['lowerStd'] as num).toDouble(),
    );

    final liveMap = Map<String, dynamic>.from(res['liveness'] as Map);
    final liveness = FrameLivenessFeatures(
      alignedLumaDownsampled:
          (liveMap['grid'] as TransferableTypedData).materialize().asUint8List(),
      eyeCenterX: (liveMap['eyeCenterX'] as num).toDouble(),
      eyeCenterY: (liveMap['eyeCenterY'] as num).toDouble(),
      noseX: (liveMap['noseX'] as num).toDouble(),
      noseY: (liveMap['noseY'] as num).toDouble(),
      eyeDistancePx: (liveMap['eyeDist'] as num).toDouble(),
      glareFraction: (liveMap['glare'] as num).toDouble(),
      moireRatio: (liveMap['moire'] as num).toDouble(),
    );

    final embTd = res['embedding'] as TransferableTypedData;
    final emb = embTd.materialize().asFloat32List().map((e) => e.toDouble()).toList(growable: false);

    return FrameExtractionOutcome(
      frame: VerifiedArcFaceFrame(
        embedding: emb,
        quality: quality,
        livenessFeatures: liveness,
        face: face,
      ),
      faceCount: 1,
    );
  }

  void dispose() {
    if (_disposed) return;
    _disposed = true;
    for (final c in _pending.values) {
      if (!c.isCompleted) {
        c.complete({'ok': false, 'failureReason': 'Worker stopped.'});
      }
    }
    _pending.clear();
    try {
      _sendPort.send({'op': 'dispose'});
    } catch (_) {}
    _receivePort.close();
    _isolate.kill(priority: Isolate.beforeNextEvent);
  }

  static void _workerEntry(Map<String, dynamic> boot) {
    final initReply = boot['replyPort'] as SendPort;
    final modelBytes =
        (boot['modelBytes'] as TransferableTypedData).materialize().asUint8List();

    final created = FaceEmbeddingService._createArcFaceInterpreter(modelBytes);
    final interpreter = created.$1;
    final xnnDelegate = created.$2;

    final workerReceive = ReceivePort();
    SendPort? clientPort;
    initReply.send(workerReceive.sendPort);

    workerReceive.listen((msg) {
      if (msg is! Map) return;
      final op = msg['op']?.toString();
      if (op == 'bind') {
        clientPort = msg['replyPort'] as SendPort?;
        return;
      }
      if (op == 'dispose') {
        interpreter.close();
        try {
          xnnDelegate?.delete();
        } catch (_) {}
        workerReceive.close();
        return;
      }
      if (op == 'extract') {
        final id = msg['id'] as int;
        try {
          final w = msg['w'] as int;
          final h = msg['h'] as int;
          final rgbBytes =
              (msg['rgb'] as TransferableTypedData).materialize().asUint8List();
          final coords = msg['coords'] as Float64List;
          double? optCoord(int idx) => coords[idx].isNaN ? null : coords[idx];

          final srcImg = img.Image.fromBytes(
            width: w,
            height: h,
            bytes: rgbBytes.buffer,
            numChannels: 3,
            order: img.ChannelOrder.rgb,
          );

          final aligned112 = FacePreprocessor.alignFace112FromCoords(
            srcImg,
            boxLeft: coords[0],
            boxTop: coords[1],
            boxWidth: coords[2] - coords[0],
            boxHeight: coords[3] - coords[1],
            leftEyeX: optCoord(4),
            leftEyeY: optCoord(5),
            rightEyeX: optCoord(6),
            rightEyeY: optCoord(7),
          );

          final qCfg = FaceQualityConfig.fromJson(
            Map<String, dynamic>.from(msg['quality'] as Map),
          );
          final quality = FacePreprocessor.evaluateFaceQualityFromCoords(
            uprightRgb: srcImg,
            boxLeft: coords[0],
            boxTop: coords[1],
            boxRight: coords[2],
            boxBottom: coords[3],
            leftEyeX: optCoord(4),
            leftEyeY: optCoord(5),
            rightEyeX: optCoord(6),
            rightEyeY: optCoord(7),
            noseX: optCoord(8),
            noseY: optCoord(9),
            mouthX: optCoord(10),
            mouthY: optCoord(11),
            aligned112: aligned112,
            config: qCfg,
          );

          if (!quality.passed) {
            clientPort?.send({
              'id': id,
              'ok': false,
              'failureReason': quality.failureReason ?? 'Face quality check failed.',
            });
            return;
          }

          final liveness = LivenessChecker.extractFeaturesFromCoords(
            aligned112: aligned112,
            leftEyeX: optCoord(4),
            leftEyeY: optCoord(5),
            rightEyeX: optCoord(6),
            rightEyeY: optCoord(7),
            noseX: optCoord(8),
            noseY: optCoord(9),
          );

          if (msg['checkSpoof'] == true) {
            final art = LivenessChecker.verifySingleFrameArtifacts(
              liveness,
              maxGlareFraction: (msg['maxGlare'] as num).toDouble(),
              maxMoireRatio: (msg['maxMoire'] as num).toDouble(),
            );
            if (!art.isLive) {
              clientPort?.send({
                'id': id,
                'ok': false,
                'failureReason': art.reason,
              });
              return;
            }
          }

          final tensors = FaceEmbeddingService.buildArcFaceNchwPair(aligned112);
          final in0 = tensors.$1
              .reshape([1, 3, FaceEmbeddingService.inputSize, FaceEmbeddingService.inputSize]);
          final in1 = tensors.$2
              .reshape([1, 3, FaceEmbeddingService.inputSize, FaceEmbeddingService.inputSize]);
          final outBuffer = List.generate(
            2,
            (_) => List<double>.filled(FaceEmbeddingService.arcFaceEmbeddingSize, 0.0),
          );
          interpreter.runForMultipleInputs([in0, in1], {0: outBuffer});

          final combined = Float32List(FaceEmbeddingService.arcFaceEmbeddingSize);
          double sumSq = 0.0;
          for (int i = 0; i < FaceEmbeddingService.arcFaceEmbeddingSize; i++) {
            final v = 0.5 * (outBuffer[0][i] + outBuffer[1][i]);
            combined[i] = v;
            sumSq += v * v;
          }
          if (sumSq > 1e-12) {
            final invNorm = 1.0 / sqrt(sumSq);
            for (int i = 0; i < FaceEmbeddingService.arcFaceEmbeddingSize; i++) {
              combined[i] = combined[i] * invNorm;
            }
          }

          clientPort?.send({
            'id': id,
            'ok': true,
            'embedding': TransferableTypedData.fromList([combined]),
            'quality': {
              'sharpness': quality.sharpnessLaplacianVar,
              'meanLuma': quality.meanLuma,
              'lumaStdDev': quality.lumaStdDev,
              'eyeDist': quality.eyeDistancePx,
              'roll': quality.rollDegrees,
              'yaw': quality.yawRatio,
              'eyeStd': quality.eyeBandStdDev,
              'lowerStd': quality.lowerFaceStdDev,
            },
            'liveness': {
              'grid': TransferableTypedData.fromList([liveness.alignedLumaDownsampled]),
              'eyeCenterX': liveness.eyeCenterX,
              'eyeCenterY': liveness.eyeCenterY,
              'noseX': liveness.noseX,
              'noseY': liveness.noseY,
              'eyeDist': liveness.eyeDistancePx,
              'glare': liveness.glareFraction,
              'moire': liveness.moireRatio,
            },
          });
        } catch (e) {
          clientPort?.send({
            'id': id,
            'ok': false,
            'failureReason': 'Worker extraction error: $e',
          });
        }
      }
    });
  }
}
