import 'dart:convert';
import 'dart:io';
import 'dart:math';

import 'package:face_detection_tflite/face_detection_tflite.dart' as face_tflite;
import 'package:path/path.dart' as p;

import '../face_embedding_service.dart';

class ProbeEvaluationSample {
  final String filePath;
  final String trueIdentity; // '__impostor__' for unenrolled impostor probes
  final bool acceptedByQuality;
  final String? rejectionReason;
  final double bestScore;
  final double secondBestScore;
  final double margin;
  final String? predictedIdentity;

  const ProbeEvaluationSample({
    required this.filePath,
    required this.trueIdentity,
    required this.acceptedByQuality,
    this.rejectionReason,
    required this.bestScore,
    required this.secondBestScore,
    required this.margin,
    this.predictedIdentity,
  });

  bool get isImpostor => trueIdentity == '__impostor__';
}

class ThresholdOperatingPoint {
  final double verifiedThreshold;
  final double minMargin;
  final int genuineTotal;
  final int genuineAccepted;
  final int genuineFalseMatch; // wrong student accepted!
  final int genuineRejected;
  final int impostorTotal;
  final int impostorAccepted;
  final double falseAcceptRate;
  final double falseRejectRate;

  const ThresholdOperatingPoint({
    required this.verifiedThreshold,
    required this.minMargin,
    required this.genuineTotal,
    required this.genuineAccepted,
    required this.genuineFalseMatch,
    required this.genuineRejected,
    required this.impostorTotal,
    required this.impostorAccepted,
    required this.falseAcceptRate,
    required this.falseRejectRate,
  });

  Map<String, dynamic> toJson() => {
        'verified_threshold': verifiedThreshold,
        'min_margin': minMargin,
        'genuine_total': genuineTotal,
        'genuine_accepted': genuineAccepted,
        'genuine_false_match': genuineFalseMatch,
        'genuine_rejected': genuineRejected,
        'impostor_total': impostorTotal,
        'impostor_accepted': impostorAccepted,
        'false_accept_rate': double.parse(falseAcceptRate.toStringAsFixed(5)),
        'false_reject_rate': double.parse(falseRejectRate.toStringAsFixed(5)),
      };
}

class EvaluationReport {
  final int enrolledStudentCount;
  final int enrolledImageCount;
  final int genuineProbeCount;
  final int impostorProbeCount;
  final int qualityRejectedCount;
  final List<ThresholdOperatingPoint> sweep;
  final ThresholdOperatingPoint recommended;
  final List<ProbeEvaluationSample> samples;

  const EvaluationReport({
    required this.enrolledStudentCount,
    required this.enrolledImageCount,
    required this.genuineProbeCount,
    required this.impostorProbeCount,
    required this.qualityRejectedCount,
    required this.sweep,
    required this.recommended,
    required this.samples,
  });

  String formatSummary() {
    final buf = StringBuffer()
      ..writeln('=== ArcFace Evaluation Report ===')
      ..writeln(
        'Enrolled: $enrolledStudentCount students ($enrolledImageCount quality-passed templates)',
      )
      ..writeln(
        'Probes: $genuineProbeCount genuine, $impostorProbeCount impostors '
        '($qualityRejectedCount rejected at quality gate)',
      )
      ..writeln('')
      ..writeln(
        'Recommended (prioritizing minimal FAR): '
        'verifiedThreshold=${recommended.verifiedThreshold.toStringAsFixed(2)}, '
        'minMargin=${recommended.minMargin.toStringAsFixed(2)} -> '
        'FAR=${(recommended.falseAcceptRate * 100).toStringAsFixed(2)}%, '
        'FRR=${(recommended.falseRejectRate * 100).toStringAsFixed(2)}%',
      )
      ..writeln('')
      ..writeln('Threshold | Margin | FAR (%) | FRR (%) | Wrong-ID | Imp-Acc');
    for (final pt in sweep) {
      if ((pt.verifiedThreshold * 100).round() % 4 != 0 &&
          pt != recommended) {
        continue;
      }
      buf.writeln(
        '  ${pt.verifiedThreshold.toStringAsFixed(2)}    |  '
        '${pt.minMargin.toStringAsFixed(2)}  |  '
        '${(pt.falseAcceptRate * 100).toStringAsFixed(2).padLeft(5)}  |  '
        '${(pt.falseRejectRate * 100).toStringAsFixed(2).padLeft(5)}  | '
        '${pt.genuineFalseMatch.toString().padLeft(8)} | '
        '${pt.impostorAccepted.toString().padLeft(7)}',
      );
    }
    return buf.toString();
  }
}

/// Evaluates FAR (False Accept Rate) and FRR (False Reject Rate) across
/// thresholds and margins using the exact production ArcFace pipeline.
///
/// Expected consented dataset structure:
///   `<datasetDir>/`
///     `enrolled/<student_id>/*.jpg|png`
///     `probes/<student_id>/*.jpg|png`
///     `impostors/*.jpg|png` (optional)
class FaceDatasetEvaluator {
  static bool _isImageFile(FileSystemEntity e) {
    if (e is! File) return false;
    final ext = p.extension(e.path).toLowerCase();
    return ext == '.jpg' || ext == '.jpeg' || ext == '.png' || ext == '.bmp';
  }

  static Future<EvaluationReport> evaluateDirectory({
    required Directory datasetDir,
    required FaceEmbeddingService embeddingService,
    required face_tflite.FaceDetector detector,
    FaceQualityConfig qualityConfig = FaceQualityConfig.standard,
    void Function(String status)? onProgress,
  }) async {
    await embeddingService.loadArcFaceModel();

    final enrolledDir = Directory(p.join(datasetDir.path, 'enrolled'));
    final probesDir = Directory(p.join(datasetDir.path, 'probes'));
    final impostorsDir = Directory(p.join(datasetDir.path, 'impostors'));

    if (!enrolledDir.existsSync() || !probesDir.existsSync()) {
      throw ArgumentError(
        'Dataset directory must contain "enrolled/<student_id>/" and "probes/<student_id>/" subfolders.',
      );
    }

    // 1. Extract gallery embeddings using identical canonical preprocessing
    final gallery = <String, List<List<double>>>{};
    int enrolledImages = 0;

    for (final studentEntity in enrolledDir.listSync().whereType<Directory>()) {
      final studentId = p.basename(studentEntity.path);
      final files = studentEntity.listSync().where(_isImageFile).toList();
      for (final file in files.whereType<File>()) {
        onProgress?.call('Enrolling $studentId: ${p.basename(file.path)}');
        final raw = await file.readAsBytes();
        final canonical = FacePreprocessor.canonicalizeImageBytes(raw);
        if (canonical == null) continue;

        final ext = await embeddingService.processCanonicalFrame(
          canonical,
          detector: detector,
          qualityConfig: qualityConfig,
          checkSingleFrameSpoof: false,
        );
        if (ext.ok && ext.frame != null) {
          gallery.putIfAbsent(studentId, () => []).add(ext.frame!.embedding);
          enrolledImages++;
        }
      }
    }

    if (gallery.isEmpty) {
      throw StateError('No quality-valid enrolled face templates were extracted.');
    }

    // 2. Evaluate genuine and impostor probes
    final samples = <ProbeEvaluationSample>[];
    int genuineCount = 0;
    int impostorCount = 0;
    int qualityRejected = 0;

    Future<void> evalProbeFile(File file, String trueId) async {
      onProgress?.call('Evaluating probe ($trueId): ${p.basename(file.path)}');
      final raw = await file.readAsBytes();
      final canonical = FacePreprocessor.canonicalizeImageBytes(raw);
      if (canonical == null) {
        qualityRejected++;
        samples.add(
          ProbeEvaluationSample(
            filePath: file.path,
            trueIdentity: trueId,
            acceptedByQuality: false,
            rejectionReason: 'Unable to decode image',
            bestScore: -1,
            secondBestScore: -1,
            margin: 0,
          ),
        );
        return;
      }

      final ext = await embeddingService.processCanonicalFrame(
        canonical,
        detector: detector,
        qualityConfig: qualityConfig,
        checkSingleFrameSpoof: true,
      );
      if (!ext.ok || ext.frame == null) {
        qualityRejected++;
        samples.add(
          ProbeEvaluationSample(
            filePath: file.path,
            trueIdentity: trueId,
            acceptedByQuality: false,
            rejectionReason: ext.failureReason ?? 'Quality rejected',
            bestScore: -1,
            secondBestScore: -1,
            margin: 0,
          ),
        );
        return;
      }

      final scored = scoreAgainstGallery(
        liveEmbedding: ext.frame!.embedding,
        gallery: gallery,
        embeddingService: embeddingService,
      );
      samples.add(
        ProbeEvaluationSample(
          filePath: file.path,
          trueIdentity: trueId,
          acceptedByQuality: true,
          bestScore: scored.bestScore,
          secondBestScore: scored.secondBestScore,
          margin: scored.margin,
          predictedIdentity: scored.bestStudentId,
        ),
      );
    }

    for (final studentEntity in probesDir.listSync().whereType<Directory>()) {
      final studentId = p.basename(studentEntity.path);
      final files = studentEntity.listSync().where(_isImageFile).toList();
      for (final file in files.whereType<File>()) {
        genuineCount++;
        await evalProbeFile(file, studentId);
      }
    }

    if (impostorsDir.existsSync()) {
      for (final file in impostorsDir
          .listSync(recursive: true)
          .where(_isImageFile)
          .whereType<File>()) {
        impostorCount++;
        await evalProbeFile(file, '__impostor__');
      }
    }

    final sweep = computeThresholdSweep(samples: samples);
    final recommended = pickStrictOperatingPoint(sweep);

    return EvaluationReport(
      enrolledStudentCount: gallery.length,
      enrolledImageCount: enrolledImages,
      genuineProbeCount: genuineCount,
      impostorProbeCount: impostorCount,
      qualityRejectedCount: qualityRejected,
      sweep: sweep,
      recommended: recommended,
      samples: samples,
    );
  }

  static ({String? bestStudentId, double bestScore, double secondBestScore, double margin})
      scoreAgainstGallery({
    required List<double> liveEmbedding,
    required Map<String, List<List<double>>> gallery,
    required FaceEmbeddingService embeddingService,
  }) {
    final perStudent = <({String id, double score})>[];
    for (final entry in gallery.entries) {
      if (entry.value.isEmpty) continue;
      final scores = entry.value
          .map((t) => embeddingService.cosineSimilarity(liveEmbedding, t))
          .toList()
        ..sort((a, b) => b.compareTo(a));
      final score = scores.length >= 2
          ? (0.70 * scores[0] + 0.30 * scores[1])
          : scores[0];
      perStudent.add((id: entry.key, score: score));
    }
    if (perStudent.isEmpty) {
      return (bestStudentId: null, bestScore: -1.0, secondBestScore: -1.0, margin: 0.0);
    }
    perStudent.sort((a, b) => b.score.compareTo(a.score));
    final best = perStudent[0];
    final second = perStudent.length > 1 ? perStudent[1].score : -1.0;
    final margin = perStudent.length > 1 ? (best.score - second) : best.score;
    return (
      bestStudentId: best.id,
      bestScore: best.score,
      secondBestScore: second,
      margin: margin,
    );
  }

  static List<ThresholdOperatingPoint> computeThresholdSweep({
    required List<ProbeEvaluationSample> samples,
    List<double>? thresholds,
    List<double> margins = const [0.00, 0.06, 0.08, 0.10, 0.12],
  }) {
    final thList = thresholds ??
        [for (int t = 44; t <= 88; t += 2) t / 100.0];
    final results = <ThresholdOperatingPoint>[];

    for (final m in margins) {
      for (final th in thList) {
        int genuineTotal = 0;
        int genuineAccepted = 0;
        int genuineFalseMatch = 0;
        int genuineRejected = 0;
        int impostorTotal = 0;
        int impostorAccepted = 0;

        for (final s in samples) {
          final accepted = s.acceptedByQuality &&
              s.predictedIdentity != null &&
              s.bestScore >= th &&
              s.margin >= m;

          if (s.isImpostor) {
            impostorTotal++;
            if (accepted) impostorAccepted++;
          } else {
            genuineTotal++;
            if (!accepted) {
              genuineRejected++;
            } else if (s.predictedIdentity == s.trueIdentity) {
              genuineAccepted++;
            } else {
              genuineFalseMatch++;
            }
          }
        }

        final falseAcceptAttempts = impostorTotal + genuineTotal;
        final falseAccepts = impostorAccepted + genuineFalseMatch;
        final far = falseAcceptAttempts > 0
            ? (falseAccepts / falseAcceptAttempts)
            : 0.0;
        final frr = genuineTotal > 0 ? (genuineRejected / genuineTotal) : 0.0;

        results.add(
          ThresholdOperatingPoint(
            verifiedThreshold: th,
            minMargin: m,
            genuineTotal: genuineTotal,
            genuineAccepted: genuineAccepted,
            genuineFalseMatch: genuineFalseMatch,
            genuineRejected: genuineRejected,
            impostorTotal: impostorTotal,
            impostorAccepted: impostorAccepted,
            falseAcceptRate: far,
            falseRejectRate: frr,
          ),
        );
      }
    }
    return results;
  }

  /// Picks an operating point prioritizing strict false-accept minimization:
  /// selects the point with the lowest FRR among points achieving minimum FAR
  /// (and preferring non-zero margin >= 0.08 on ties).
  static ThresholdOperatingPoint pickStrictOperatingPoint(
    List<ThresholdOperatingPoint> sweep, {
    double maxAllowedFar = 0.005,
  }) {
    if (sweep.isEmpty) {
      throw ArgumentError('Sweep cannot be empty');
    }
    var eligible = sweep.where((p) => p.falseAcceptRate <= maxAllowedFar).toList();
    if (eligible.isEmpty) {
      final minFar = sweep.map((p) => p.falseAcceptRate).reduce(min);
      eligible = sweep
          .where((p) => (p.falseAcceptRate - minFar).abs() < 1e-6)
          .toList();
    }
    eligible.sort((a, b) {
      final frrCmp = a.falseRejectRate.compareTo(b.falseRejectRate);
      if (frrCmp != 0) return frrCmp;
      final marginCmp = b.minMargin.compareTo(a.minMargin);
      if (marginCmp != 0) return marginCmp;
      return b.verifiedThreshold.compareTo(a.verifiedThreshold);
    });
    return eligible.first;
  }

  static Future<void> writeJsonReport(
    EvaluationReport report,
    File outFile,
  ) async {
    final payload = {
      'enrolled_students': report.enrolledStudentCount,
      'enrolled_images': report.enrolledImageCount,
      'genuine_probes': report.genuineProbeCount,
      'impostor_probes': report.impostorProbeCount,
      'quality_rejected_probes': report.qualityRejectedCount,
      'recommended': report.recommended.toJson(),
      'sweep': report.sweep.map((e) => e.toJson()).toList(),
    };
    await outFile.writeAsString(
      const JsonEncoder.withIndent('  ').convert(payload),
    );
  }
}
