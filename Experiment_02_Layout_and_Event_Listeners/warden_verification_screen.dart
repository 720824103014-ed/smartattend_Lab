import 'dart:async';
import 'dart:io';
import 'dart:typed_data';

import 'package:camera/camera.dart';
import 'package:face_detection_tflite/face_detection_tflite.dart' as face_tflite;
import 'package:flutter/material.dart';
import 'package:flutter_litert/flutter_litert.dart' show rotationForFrame;

import '../face_embedding_service.dart';
import '../services/api_service.dart';
import '../services/sync_service.dart';
import '../widgets/threshold_settings_dialog.dart';
import 'login_screen.dart';

class WardenVerificationScreen extends StatefulWidget {
  const WardenVerificationScreen({super.key});

  @override
  State<WardenVerificationScreen> createState() => _WardenVerificationScreenState();
}

class _WardenVerificationScreenState extends State<WardenVerificationScreen> {
  String _selectedMeal = 'Lunch';
  final List<String> _meals = ['Breakfast', 'Lunch', 'Snacks', 'Dinner'];

  CameraController? _cameraController;
  face_tflite.FaceDetector? _faceDetector;
  FaceEmbeddingService? _embeddingService;

  static const int _maxBadFrameRetries = 5;

  bool _isDetecting = false;
  bool _isDisposing = false;
  bool _flashOn = false;
  bool _screenFillLightOn = false;
  bool _isLowLight = false;
  double _currentExposureOffset = 0.0;
  double _minExposureOffset = 0.0;
  double _maxExposureOffset = 0.0;
  int _faceCount = 0;
  DateTime? _lastFrameProcessedAt;
  DateTime? _cooldownUntil;
  String _statusMessage = 'Initializing camera & ArcFace model...';

  ConsecutiveMatchTracker _matchTracker = ConsecutiveMatchTracker(
    requiredFrames: SyncService.instance.matchConfig.requiredConsecutiveFrames,
  );
  final List<FrameLivenessFeatures> _livenessFrames = [];
  int _consecutiveUnsureFrames = 0;
  int _consecutiveDecodeErrors = 0;
  bool _manualFallbackShownForStreak = false;

  Map<String, dynamic>? _lastResultStudent;
  double? _lastMatchConfidence;
  String? _lastOutcomeStatus; // 'synced', 'offline_queued', 'duplicate', 'unsure'
  String? _lastOutcomeMessage;

  int _pendingOfflineCount = 0;
  int _arcFaceTemplateCount = 0;
  int _needsReenrollmentCount = 0;
  bool _isSyncingData = false;
  String _wardenName = 'Warden';
  String _assignedHostel = 'Hostel';

  final TextEditingController _manualSearchController = TextEditingController();
  List<Map<String, dynamic>> _filteredStudents = [];

  @override
  void initState() {
    super.initState();
    _loadWardenProfile();
    _initServices();
    _updatePendingOfflineCount();
  }

  @override
  void dispose() {
    _isDisposing = true;
    final ctrl = _cameraController;
    _cameraController = null;
    if (ctrl != null) {
      if (_flashOn && (Platform.isAndroid || Platform.isIOS)) {
        try {
          unawaited(ctrl.setFlashMode(FlashMode.off).catchError((_) {}));
        } catch (_) {}
      }
      if (ctrl.value.isStreamingImages) {
        try {
          unawaited(ctrl.stopImageStream().catchError((_) {}));
        } catch (_) {}
      }
      ctrl.dispose();
    }
    _faceDetector?.dispose();
    _faceDetector = null;
    _embeddingService?.close();
    _manualSearchController.dispose();
    super.dispose();
  }

  Future<void> _loadWardenProfile() async {
    try {
      final savedName = await ApiService.getSavedUsername();
      final savedHostelId = await ApiService.getSavedHostelId();
      if (mounted && savedName != null && savedName.isNotEmpty) {
        setState(() {
          _wardenName = savedName;
          _assignedHostel = 'Hostel ${savedHostelId ?? ''}';
        });
        return;
      }
      final user = await ApiService.getCurrentUser();
      if (mounted) {
        setState(() {
          _wardenName = user['username'] ?? 'Warden';
          _assignedHostel = 'Hostel ${user['hostel_id'] ?? ''}';
        });
      }
    } catch (_) {}
  }

  Future<void> _initServices() async {
    _embeddingService = FaceEmbeddingService();
    await _embeddingService!.loadArcFaceModel();
    await _initCamera();
    await SyncService.instance.loadFaceCacheFromSqlite();
    _refreshLocalTemplateStats();
    _filterStudentsList();
    // Sync changed students & face embeddings into SQLite on screen open
    await _syncFromCentral(silent: true);
  }

  void _refreshLocalTemplateStats() {
    final cached = SyncService.instance.cachedFaces;
    final arcCount = cached.where((s) => s.hasArcFace).length;
    final reenrollCount = cached.where((s) => s.needsArcFaceReenrollment).length;
    if (mounted) {
      setState(() {
        _arcFaceTemplateCount = arcCount;
        _needsReenrollmentCount = reenrollCount;
      });
    }
  }

  Future<void> _openThresholdSettings() async {
    final changed = await showWardenThresholdDialog(context);
    if (!changed || !mounted) return;
    _resetVerificationStreak();
    final active = SyncService.instance.matchConfig.verifiedThreshold;
    setState(() {
      _statusMessage =
          'Threshold updated to ${active.toStringAsFixed(2)} (${(active * 100).round()}%)';
    });
    _showMessage(
      'Active match threshold set to ${active.toStringAsFixed(2)}',
      const Color(0xFF0F766E),
    );
  }

  Future<void> _initCamera() async {
    try {
      final cameras = await availableCameras();
      if (cameras.isEmpty) {
        if (mounted) setState(() => _statusMessage = 'No camera found on device');
        return;
      }

      final camera = cameras.firstWhere(
        (c) => c.lensDirection == CameraLensDirection.back,
        orElse: () => cameras.first,
      );

      final controller = CameraController(
        camera,
        ResolutionPreset.medium,
        enableAudio: false,
        imageFormatGroup: Platform.isAndroid
            ? ImageFormatGroup.yuv420
            : (Platform.isIOS ? ImageFormatGroup.bgra8888 : null),
      );
      _cameraController = controller;

      _faceDetector = await face_tflite.FaceDetector.create(
        model: camera.lensDirection == CameraLensDirection.back
            ? face_tflite.FaceDetectionModel.backCamera
            : face_tflite.FaceDetectionModel.frontCamera,
        minFaceSize: 0.12,
      );

      await controller.initialize();
      if (!mounted) return;

      if (Platform.isAndroid || Platform.isIOS) {
        try {
          _minExposureOffset = await controller.getMinExposureOffset();
          _maxExposureOffset = await controller.getMaxExposureOffset();
        } catch (_) {
          _minExposureOffset = 0.0;
          _maxExposureOffset = 0.0;
        }
      }

      setState(() {
        _statusMessage = 'Auto-scan active – Look at camera';
      });

      await controller.startImageStream(_processCameraFrame);
    } catch (e) {
      if (mounted) {
        setState(() => _statusMessage = 'Camera error: $e');
      }
    }
  }

  Future<void> _toggleFlash() async {
    if (Platform.isAndroid || Platform.isIOS) {
      final ctrl = _cameraController;
      if (ctrl == null || !ctrl.value.isInitialized) return;
      final next = !_flashOn;
      try {
        await ctrl.setFlashMode(next ? FlashMode.torch : FlashMode.off);
        if (mounted) setState(() => _flashOn = next);
      } catch (e) {
        if (mounted) {
          _showMessage('Flash unavailable on this camera: $e', Colors.orange.shade800);
        }
      }
    } else {
      setState(() => _screenFillLightOn = !_screenFillLightOn);
    }
  }

  Future<void> _adjustAutoExposure(bool isDark) async {
    if (!Platform.isAndroid && !Platform.isIOS) return;
    final ctrl = _cameraController;
    if (ctrl == null || !ctrl.value.isInitialized) return;
    if (_maxExposureOffset <= _minExposureOffset) return;

    final target = isDark
        ? (_maxExposureOffset < 1.2 ? _maxExposureOffset : 1.2)
            .clamp(_minExposureOffset, _maxExposureOffset)
        : 0.0.clamp(_minExposureOffset, _maxExposureOffset);
    if ((target - _currentExposureOffset).abs() < 0.2) return;
    _currentExposureOffset = target;
    try {
      await ctrl.setExposureOffset(target);
    } catch (_) {}
  }

  void _handleBadFrameError() {
    _resetVerificationStreak();
    _consecutiveDecodeErrors++;
    final limitReached = _consecutiveDecodeErrors >= _maxBadFrameRetries;
    if (!mounted) return;
    setState(() {
      _faceCount = 0;
      if (limitReached) {
        _lastResultStudent = null;
        _lastOutcomeStatus = 'unsure';
        _lastOutcomeMessage =
            'Unable to read camera frames cleanly. Please use Manual Verify below.';
        _statusMessage =
            'Camera frame unavailable — use Manual Verify below.';
        _cooldownUntil = DateTime.now().add(const Duration(seconds: 2));
      } else {
        _statusMessage =
            'Camera frame unreadable — retrying ($_consecutiveDecodeErrors/$_maxBadFrameRetries)...';
      }
    });
    if (limitReached && !_manualFallbackShownForStreak && mounted) {
      _manualFallbackShownForStreak = true;
      WidgetsBinding.instance.addPostFrameCallback((_) {
        if (mounted && _lastOutcomeStatus == 'unsure') {
          _openManualVerificationSheet();
        }
      });
    }
  }

  Future<void> _processCameraFrame(CameraImage image) async {
    if (_isDisposing ||
        !mounted ||
        _isDetecting ||
        _faceDetector == null ||
        _embeddingService == null ||
        _cameraController == null ||
        !_cameraController!.value.isInitialized) {
      return;
    }
    final now = DateTime.now();
    if (_lastFrameProcessedAt != null &&
        now.difference(_lastFrameProcessedAt!).inMilliseconds < 80) {
      return;
    }
    _isDetecting = true;
    _lastFrameProcessedAt = now;

    try {
      final inCooldown = _cooldownUntil != null && now.isBefore(_cooldownUntil!);
      if (inCooldown) return;

      final int rotDeg;
      if (Platform.isAndroid || Platform.isIOS) {
        final rotation = rotationForFrame(
          width: image.width,
          height: image.height,
          sensorOrientation: _cameraController!.description.sensorOrientation,
          isFrontCamera:
              _cameraController!.description.lensDirection ==
              CameraLensDirection.front,
          deviceOrientation: _cameraController!.value.deviceOrientation,
        );
        rotDeg = FacePreprocessor.rotationToDegrees(rotation);
      } else {
        rotDeg = 0;
      }

      final matchCfg = SyncService.instance.matchConfig;
      final qualCfg = SyncService.instance.qualityConfig;
      final liveCfg = SyncService.instance.livenessConfig;
      if (_matchTracker.requiredFrames != matchCfg.requiredConsecutiveFrames) {
        _matchTracker = ConsecutiveMatchTracker(
          requiredFrames: matchCfg.requiredConsecutiveFrames,
        );
        _livenessFrames.clear();
      }

      // Unified preprocessing: converts CameraImage into exact upright RGB canonical frame
      final extraction = await _embeddingService!.processCameraImageFrame(
        image,
        rotationDegrees: rotDeg,
        detector: _faceDetector!,
        qualityConfig: qualCfg,
        livenessConfig: liveCfg,
        sourceLabel: 'wardenVerification',
      );

      if (!mounted || _isDisposing) return;

      if (extraction.isDecodeError) {
        _handleBadFrameError();
        return;
      }

      if (extraction.frameMeanLuma != null) {
        final lowNow = extraction.lowLightEnhanced ||
            extraction.frameMeanLuma! < FacePreprocessor.lowLightLumaThreshold;
        if (lowNow != _isLowLight) {
          _isLowLight = lowNow;
          unawaited(_adjustAutoExposure(lowNow));
        }
      }

      _consecutiveDecodeErrors = 0;
      _manualFallbackShownForStreak = false;

      if (!extraction.ok || extraction.frame == null) {
        _resetVerificationStreak();
        final reason = extraction.failureReason ?? 'Waiting for clear face...';
        if (extraction.faceCount == 0) {
          _consecutiveUnsureFrames = 0;
        } else {
          _consecutiveUnsureFrames++;
        }
        setState(() {
          _faceCount = extraction.faceCount;
          _statusMessage = reason;
          if (_consecutiveUnsureFrames >= 3) {
            _lastResultStudent = null;
            _lastOutcomeStatus = 'unsure';
            _lastOutcomeMessage = reason;
          }
        });
        return;
      }

      final fastGallery = SyncService.instance.fastGallery;
      if (_arcFaceTemplateCount == 0 || fastGallery.isEmpty) {
        _resetVerificationStreak();
        setState(() {
          _faceCount = 1;
          _statusMessage =
              'No ArcFace 128-d templates synced ($_needsReenrollmentCount need re-enrolment). Use Manual or Sync.';
          _lastResultStudent = null;
          _lastOutcomeStatus = 'unsure';
          _lastOutcomeMessage = _statusMessage;
        });
        return;
      }

      final frame = extraction.frame!;
      final result = _embeddingService!.matchEmbeddingFast(
        liveEmbedding: frame.embedding,
        gallery: fastGallery,
        verifiedThreshold: matchCfg.verifiedThreshold,
        singleCandidateThreshold: matchCfg.singleCandidateThreshold,
        ambiguousFloor: matchCfg.ambiguousFloor,
        minMargin: matchCfg.minMargin,
      );

      if (result.decision != MatchDecision.verified ||
          result.matchedStudent == null) {
        _resetVerificationStreak();
        _consecutiveUnsureFrames++;
        setState(() {
          _faceCount = 1;
          _statusMessage = result.reason;
          if (_consecutiveUnsureFrames >= 2) {
            _lastResultStudent = null;
            _lastOutcomeStatus = 'unsure';
            _lastOutcomeMessage = result.reason;
          }
        });
        return;
      }

      final uuid =
          (result.matchedStudent!['student_uuid'] ?? result.matchedStudent!['id'])
              .toString();
      if (_matchTracker.currentCandidateUuid != null &&
          _matchTracker.currentCandidateUuid != uuid) {
        _livenessFrames.clear();
      }
      _livenessFrames.add(frame.livenessFeatures);

      final consensus = _matchTracker.recordMatch(
        studentUuid: uuid,
        student: result.matchedStudent!,
        score: result.bestScore,
        margin: result.margin,
      );

      if (consensus == null) {
        _consecutiveUnsureFrames = 0;
        setState(() {
          _faceCount = 1;
          _statusMessage =
              'Confirming identity (${_matchTracker.currentCount}/${_matchTracker.requiredFrames}) — keep looking & blink slightly';
        });
        return;
      }

      // Check temporal liveness across the consecutive agreeing frames
      final livenessRes = LivenessChecker.verifyBurstLiveness(
        _livenessFrames,
        minTemporalMad: liveCfg.minTemporalMad,
        maxGlareFraction: liveCfg.maxGlareFraction,
        maxMoireRatio: liveCfg.maxMoireRatio,
      );
      _livenessFrames.clear();

      if (!livenessRes.isLive) {
        _consecutiveUnsureFrames++;
        setState(() {
          _faceCount = 1;
          _lastResultStudent = null;
          _lastOutcomeStatus = 'unsure';
          _lastOutcomeMessage = livenessRes.reason;
          _statusMessage = livenessRes.reason;
        });
        _cooldownUntil = DateTime.now().add(const Duration(seconds: 2));
        return;
      }

      _consecutiveUnsureFrames = 0;
      _cooldownUntil = DateTime.now().add(const Duration(seconds: 4));
      await _markAttendanceAutomatically(
        consensus.student,
        matchScore: consensus.avgScore,
      );
    } catch (e) {
      FacePreprocessor.logCaptureDiagnostics(
        stage: 'wardenVerificationCatch',
        bytes: Uint8List(0),
        note: 'error:$e',
      );
      _handleBadFrameError();
    } finally {
      _isDetecting = false;
    }
  }

  Future<void> _markAttendanceAutomatically(
    Map<String, dynamic> student, {
    required double? matchScore,
    String method = 'Face Recognition',
  }) async {
    final studentUuid = student['student_uuid'] ?? student['id'] ?? '';
    final name = student['name'] ?? 'Unknown';
    final roll = student['rollNo'] ?? student['roll_number'] ?? '';
    final today = _formatDate(DateTime.now());

    final result = await SyncService.instance.recordMealAttendance(
      studentUuid: studentUuid,
      name: name,
      rollNumber: roll,
      meal: _selectedMeal,
      date: today,
      campusCode: student['campus_code'] ?? student['college'],
      hostelCode: student['hostel_code'],
      department: student['department'],
      year: int.tryParse(student['year']?.toString() ?? '1'),
      verificationMethod: method,
      matchScore: matchScore,
      optimisticUpload: true,
      onBackgroundUploadComplete: (bgStatus, bgMessage) {
        if (!mounted) return;
        _updatePendingOfflineCount();
        setState(() {
          if (_lastResultStudent != null &&
              (_lastResultStudent!['student_uuid'] ?? _lastResultStudent!['id']) ==
                  studentUuid) {
            _lastOutcomeStatus = bgStatus;
            _lastOutcomeMessage = bgMessage;
          }
        });
      },
    );

    await _updatePendingOfflineCount();

    if (!mounted) return;
    final status = result['status']?.toString() ?? 'synced';
    final message = result['message']?.toString() ?? '';

    setState(() {
      _lastResultStudent = student;
      _lastMatchConfidence = matchScore;
      _lastOutcomeStatus = status;
      _lastOutcomeMessage = message;
      _statusMessage = status == 'duplicate'
          ? 'Duplicate blocked: $name already marked for $_selectedMeal'
          : 'Marked $_selectedMeal for $name';
    });

    if (status == 'synced' || status == 'optimistic_queued') {
      _showMessage(message, Colors.green);
    } else if (status == 'offline_queued') {
      _showMessage(message, Colors.blue.shade700);
    } else if (status == 'duplicate') {
      _showMessage(message, Colors.orange.shade900);
    }
  }

  Future<void> _syncFromCentral({
    bool silent = false,
    bool fullSync = false,
  }) async {
    setState(() => _isSyncingData = true);
    try {
      final res = await SyncService.instance.syncDownStudentsAndTemplates(
        fullSync: fullSync,
      );
      await SyncService.instance.flushOfflineAttendance();
      await _updatePendingOfflineCount();
      _refreshLocalTemplateStats();
      _filterStudentsList(_manualSearchController.text);

      if (mounted && !silent) {
        _showMessage(
          'Sync successful: ${res['students']} student updates & ${res['templates']} face template updates applied.',
          Colors.green,
        );
      }
    } catch (e) {
      if (mounted && !silent) {
        _showMessage('Sync failed: $e\nCheck Wi-Fi and server IP.', Colors.red);
      }
    } finally {
      if (mounted) setState(() => _isSyncingData = false);
    }
  }

  Future<void> _updatePendingOfflineCount() async {
    final count = await SyncService.instance.getPendingOfflineCount();
    if (mounted) setState(() => _pendingOfflineCount = count);
  }

  void _filterStudentsList([String query = '']) {
    final all = SyncService.instance.cachedFaces.map((e) => e.toMap()).toList();

    if (query.isEmpty) {
      setState(() => _filteredStudents = all);
    } else {
      final q = query.toLowerCase();
      setState(() {
        _filteredStudents = all.where((s) {
          final name = (s['name'] ?? '').toString().toLowerCase();
          final roll = (s['rollNo'] ?? s['roll_number'] ?? '').toString().toLowerCase();
          return name.contains(q) || roll.contains(q);
        }).toList();
      });
    }
  }

  void _resetVerificationStreak() {
    _matchTracker.reset();
    _livenessFrames.clear();
  }

  Future<void> _openManualVerificationSheet() async {
    _filterStudentsList('');
    _manualSearchController.clear();
    await showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      builder: (ctx) {
        String q = '';
        return StatefulBuilder(
          builder: (ctx, setModalState) {
            final all = SyncService.instance.cachedFaces
                .where((s) => s.isActive)
                .toList()
              ..sort((a, b) {
                // Prioritize students who need ArcFace re-enrolment at top
                final aNeeds = a.needsArcFaceReenrollment ? 0 : 1;
                final bNeeds = b.needsArcFaceReenrollment ? 0 : 1;
                if (aNeeds != bNeeds) return aNeeds.compareTo(bNeeds);
                return a.name.compareTo(b.name);
              });
            final matches = (q.isEmpty
                    ? all
                    : all.where((s) {
                        final n = s.name.toLowerCase();
                        final r = s.rollNumber.toLowerCase();
                        return n.contains(q.toLowerCase()) ||
                            r.contains(q.toLowerCase());
                      }))
                .toList();
            return SafeArea(
              child: Padding(
                padding: EdgeInsets.only(
                  left: 16,
                  right: 16,
                  top: 16,
                  bottom: MediaQuery.of(ctx).viewInsets.bottom + 16,
                ),
                child: SizedBox(
                  height: MediaQuery.of(ctx).size.height * 0.65,
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      const Text(
                        'Manual Verification (Recorded as Manual)',
                        style: TextStyle(
                          fontSize: 17,
                          fontWeight: FontWeight.bold,
                        ),
                      ),
                      const SizedBox(height: 6),
                      const Text(
                        'Students awaiting ArcFace re-enrolment (192-d legacy / missing) are listed first.',
                        style: TextStyle(fontSize: 12, color: Colors.black54),
                      ),
                      const SizedBox(height: 12),
                      TextField(
                        autofocus: true,
                        decoration: const InputDecoration(
                          hintText: 'Search student name or roll number...',
                          prefixIcon: Icon(Icons.search),
                          border: OutlineInputBorder(),
                        ),
                        onChanged: (v) => setModalState(() => q = v.trim()),
                      ),
                      const SizedBox(height: 12),
                      Expanded(
                        child: matches.isEmpty
                            ? const Center(child: Text('No matching students.'))
                            : ListView.builder(
                                itemCount: matches.length,
                                itemBuilder: (_, idx) {
                                  final cachedStu = matches[idx];
                                  final st = cachedStu.toMap();
                                  final reEnrolBadge = cachedStu.hasLegacyOnly
                                      ? ' • Legacy 192-d (Re-enrol)'
                                      : (cachedStu.needsArcFaceReenrollment
                                          ? ' • Needs ArcFace'
                                          : '');
                                  return ListTile(
                                    leading: CircleAvatar(
                                      backgroundColor:
                                          cachedStu.needsArcFaceReenrollment
                                              ? Colors.amber.shade100
                                              : null,
                                      child: Icon(
                                        Icons.person,
                                        color: cachedStu.needsArcFaceReenrollment
                                            ? Colors.amber.shade900
                                            : null,
                                      ),
                                    ),
                                    title: Text(cachedStu.name),
                                    subtitle: Text(
                                      'Roll: ${cachedStu.rollNumber} • Hostel ${cachedStu.hostelCode}$reEnrolBadge',
                                    ),
                                    trailing: ElevatedButton(
                                      onPressed: () async {
                                        Navigator.of(ctx).pop();
                                        await _markAttendanceAutomatically(
                                          st,
                                          matchScore: null,
                                          method: 'Manual',
                                        );
                                      },
                                      child: const Text('Mark Manual'),
                                    ),
                                  );
                                },
                              ),
                      ),
                    ],
                  ),
                ),
              ),
            );
          },
        );
      },
    );
  }

  void _showLivenessLimitsInfo() {
    final cfg = SyncService.instance.matchConfig;
    final qual = SyncService.instance.qualityConfig;
    final status = cfg.calibratedOnDataset ? 'Calibrated on consented dataset' : 'Provisional defaults (uncalibrated)';
    showDialog<void>(
      context: context,
      builder: (_) => AlertDialog(
        title: const Text('Biometric & Liveness Limits'),
        content: Text(
          'Thresholds: $status\n'
          'Verified >= ${cfg.verifiedThreshold.toStringAsFixed(2)} '
          '(single-gallery >= ${cfg.singleCandidateThreshold.toStringAsFixed(2)}), '
          'margin >= ${cfg.minMargin.toStringAsFixed(2)}, '
          'frames=${cfg.requiredConsecutiveFrames}, '
          'blur>=${qual.minSharpnessLaplacianVar.toStringAsFixed(0)}\n\n'
          '${LivenessChecker.limitsExplanation}',
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.of(context).pop(),
            child: const Text('OK'),
          ),
        ],
      ),
    );
  }

  String _formatDate(DateTime dt) {
    return '${dt.year}-${dt.month.toString().padLeft(2, '0')}-${dt.day.toString().padLeft(2, '0')}';
  }

  void _showMessage(String msg, Color color) {
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(content: Text(msg), backgroundColor: color, duration: const Duration(seconds: 3)),
    );
  }

  Color _outcomeColor(String? status) {
    switch (status) {
      case 'synced':
      case 'optimistic_queued':
        return const Color(0xFF16A34A);
      case 'offline_queued':
        return const Color(0xFF1D4ED8);
      case 'duplicate':
        return const Color(0xFFEA580C);
      default:
        return const Color(0xFF0F766E);
    }
  }

  IconData _outcomeIcon(String? status) {
    switch (status) {
      case 'synced':
      case 'optimistic_queued':
        return Icons.check_circle;
      case 'offline_queued':
        return Icons.cloud_upload_outlined;
      case 'duplicate':
        return Icons.block;
      default:
        return Icons.verified_user;
    }
  }

  @override
  Widget build(BuildContext context) {
    final outcomeColor = _outcomeColor(_lastOutcomeStatus);

    return Scaffold(
      appBar: AppBar(
        title: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            const Text('SmartAttend • Warden Auto-Scan (Rear Cam)', style: TextStyle(fontSize: 17, fontWeight: FontWeight.bold)),
            Text(
              '$_wardenName • $_assignedHostel • $_arcFaceTemplateCount ArcFace • Thr ${SyncService.instance.matchConfig.verifiedThreshold.toStringAsFixed(2)}${_needsReenrollmentCount > 0 ? ' ($_needsReenrollmentCount re-enrol)' : ''}',
              style: const TextStyle(fontSize: 11, color: Colors.white70),
            ),
          ],
        ),
        backgroundColor: const Color(0xFF0F766E),
        foregroundColor: Colors.white,
        actions: [
          IconButton(
            icon: Icon(
              (Platform.isAndroid || Platform.isIOS)
                  ? (_flashOn ? Icons.flash_on : Icons.flash_off)
                  : (_screenFillLightOn ? Icons.wb_sunny : Icons.wb_sunny_outlined),
              color: (_flashOn || _screenFillLightOn) ? Colors.amberAccent : Colors.white,
            ),
            tooltip: (Platform.isAndroid || Platform.isIOS)
                ? (_flashOn ? 'Turn Flash Off' : 'Turn Flash On')
                : (_screenFillLightOn ? 'Turn Fill Light Off' : 'Turn Fill Light On'),
            onPressed: _toggleFlash,
          ),
          IconButton(
            icon: const Icon(Icons.tune),
            tooltip: 'Adjust Match Threshold',
            onPressed: _openThresholdSettings,
          ),
          IconButton(
            icon: const Icon(Icons.info_outline),
            tooltip: 'Accuracy & Liveness Limits',
            onPressed: _showLivenessLimitsInfo,
          ),
          if (_pendingOfflineCount > 0)
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 12),
              child: Container(
                padding: const EdgeInsets.symmetric(horizontal: 8),
                decoration: BoxDecoration(color: Colors.amber.shade400, borderRadius: BorderRadius.circular(12)),
                child: Center(
                  child: Text('$_pendingOfflineCount pending', style: const TextStyle(color: Colors.black87, fontWeight: FontWeight.bold, fontSize: 11)),
                ),
              ),
            ),

          IconButton(
            icon: _isSyncingData ? const SizedBox(width: 18, height: 18, child: CircularProgressIndicator(color: Colors.white, strokeWidth: 2)) : const Icon(Icons.sync),
            tooltip: 'Sync Students & Faces',
            onPressed: _isSyncingData ? null : () => _syncFromCentral(silent: false),
          ),
          IconButton(
            icon: const Icon(Icons.logout),
            tooltip: 'Logout',
            onPressed: () async {
              await ApiService.logout();
              if (!context.mounted) return;
              Navigator.of(context).pushReplacement(
                MaterialPageRoute(builder: (_) => const LoginScreen(role: 'warden')),
              );
            },
          ),
        ],
      ),
      body: SingleChildScrollView(
        child: Column(
          children: [
            // ==================== MEAL SESSION SELECTOR ====================
            Container(
              padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
              color: const Color(0xFFF0FDFA),
              child: Row(
                children: [
                  const Text('Meal Session:', style: TextStyle(fontWeight: FontWeight.bold, color: Color(0xFF134E4A))),
                  const SizedBox(width: 12),
                  Expanded(
                    child: SingleChildScrollView(
                      scrollDirection: Axis.horizontal,
                      child: Row(
                        children: _meals.map((meal) {
                          final isSel = _selectedMeal == meal;
                          return Padding(
                            padding: const EdgeInsets.only(right: 8),
                            child: ChoiceChip(
                              label: Text(meal, style: TextStyle(color: isSel ? Colors.white : const Color(0xFF134E4A), fontWeight: FontWeight.bold)),
                              selected: isSel,
                              selectedColor: const Color(0xFF0F766E),
                              onSelected: (_) => setState(() {
                                _selectedMeal = meal;
                                _lastResultStudent = null;
                                _lastOutcomeStatus = null;
                                _lastOutcomeMessage = null;
                              }),
                            ),
                          );
                        }).toList(),
                      ),
                    ),
                  ),
                ],
              ),
            ),

            // ==================== AUTOMATIC CAMERA SCANNER ====================
            Padding(
              padding: const EdgeInsets.all(16),
              child: Card(
                elevation: 4,
                shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
                clipBehavior: Clip.antiAlias,
                child: Column(
                  children: [
                    Container(
                      height: 320,
                      width: double.infinity,
                      decoration: BoxDecoration(
                        color: _screenFillLightOn ? Colors.white : Colors.black87,
                        border: _screenFillLightOn
                            ? Border.all(color: Colors.white, width: 28)
                            : null,
                      ),
                      child: Stack(
                        fit: StackFit.expand,
                        children: [
                          (_cameraController != null && _cameraController!.value.isInitialized)
                              ? CameraPreview(_cameraController!)
                              : Center(child: Text(_statusMessage, style: const TextStyle(color: Colors.white70))),
                          if (_isLowLight)
                            Positioned(
                              top: 10,
                              left: 10,
                              child: Container(
                                padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
                                decoration: BoxDecoration(
                                  color: Colors.black.withValues(alpha: 0.65),
                                  borderRadius: BorderRadius.circular(14),
                                ),
                                child: Row(
                                  mainAxisSize: MainAxisSize.min,
                                  children: [
                                    const Icon(Icons.nightlight_round, color: Colors.amberAccent, size: 14),
                                    const SizedBox(width: 4),
                                    Text(
                                      (_flashOn || _screenFillLightOn) ? 'Low Light • Boost On' : 'Low Light • Tap Flash',
                                      style: const TextStyle(color: Colors.white, fontSize: 11, fontWeight: FontWeight.w600),
                                    ),
                                  ],
                                ),
                              ),
                            ),
                          Positioned(
                            top: 8,
                            right: 8,
                            child: Material(
                              color: (_flashOn || _screenFillLightOn)
                                  ? Colors.amber.shade600
                                  : Colors.black.withValues(alpha: 0.55),
                              shape: const CircleBorder(),
                              child: IconButton(
                                icon: Icon(
                                  (Platform.isAndroid || Platform.isIOS)
                                      ? (_flashOn ? Icons.flash_on : Icons.flash_off)
                                      : (_screenFillLightOn ? Icons.wb_sunny : Icons.wb_sunny_outlined),
                                  color: Colors.white,
                                  size: 20,
                                ),
                                tooltip: (Platform.isAndroid || Platform.isIOS)
                                    ? (_flashOn ? 'Turn Flash Off' : 'Turn Flash On')
                                    : (_screenFillLightOn ? 'Turn Fill Light Off' : 'Turn Fill Light On'),
                                onPressed: _toggleFlash,
                              ),
                            ),
                          ),
                        ],
                      ),
                    ),

                    // Automatic Scan Status Bar
                    Container(
                      width: double.infinity,
                      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
                      color: _matchTracker.currentCount > 0
                          ? Colors.teal.shade100
                          : (_faceCount == 1 ? Colors.green.shade100 : Colors.grey.shade200),
                      child: Row(
                        mainAxisAlignment: MainAxisAlignment.center,
                        children: [
                          if (_matchTracker.currentCount > 0)
                            const SizedBox(width: 18, height: 18, child: CircularProgressIndicator(strokeWidth: 2, color: Color(0xFF0F766E)))
                          else
                            Icon(_faceCount == 1 ? Icons.face : Icons.center_focus_strong, color: _faceCount == 1 ? Colors.green.shade800 : Colors.grey.shade700, size: 20),
                          const SizedBox(width: 8),
                          Flexible(
                            child: Text(
                              _statusMessage,
                              textAlign: TextAlign.center,
                              style: TextStyle(
                                fontWeight: FontWeight.bold,
                                color: _faceCount == 1 ? Colors.green.shade900 : Colors.black87,
                              ),
                            ),
                          ),
                        ],
                      ),
                    ),
                  ],
                ),
              ),
            ),

            // ==================== UNSURE -> NOTHING MARKED + MANUAL FALLBACK ====================
            if (_lastResultStudent == null && _lastOutcomeStatus == 'unsure')
              Padding(
                padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 6),
                child: Card(
                  color: Colors.amber.shade50,
                  shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(14),
                    side: BorderSide(color: Colors.orange.shade400, width: 1.5),
                  ),
                  child: Padding(
                    padding: const EdgeInsets.all(14),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: [
                        Row(
                          children: [
                            Icon(Icons.warning_amber_rounded, color: Colors.orange.shade900),
                            const SizedBox(width: 8),
                            const Expanded(
                              child: Text(
                                'Not Verified — Nothing Marked',
                                style: TextStyle(fontWeight: FontWeight.bold, fontSize: 15),
                              ),
                            ),
                          ],
                        ),
                        const SizedBox(height: 6),
                        Text(
                          _lastOutcomeMessage ?? 'Verification unsure.',
                          style: TextStyle(color: Colors.grey.shade800, fontSize: 13),
                        ),
                        const SizedBox(height: 12),
                        Row(
                          children: [
                            Expanded(
                              child: OutlinedButton.icon(
                                icon: const Icon(Icons.refresh),
                                label: const Text('Retry Scan'),
                                onPressed: () {
                                  _resetVerificationStreak();
                                  _consecutiveUnsureFrames = 0;
                                  _consecutiveDecodeErrors = 0;
                                  _manualFallbackShownForStreak = false;
                                  setState(() {
                                    _lastOutcomeStatus = null;
                                    _lastOutcomeMessage = null;
                                    _cooldownUntil = null;
                                    _statusMessage = 'Ready — Look straight at camera';
                                  });
                                },
                              ),
                            ),
                            const SizedBox(width: 10),
                            Expanded(
                              child: ElevatedButton.icon(
                                style: ElevatedButton.styleFrom(
                                  backgroundColor: const Color(0xFF0F766E),
                                  foregroundColor: Colors.white,
                                ),
                                icon: const Icon(Icons.edit_note),
                                label: const Text('Manual Verify'),
                                onPressed: _openManualVerificationSheet,
                              ),
                            ),
                          ],
                        ),
                      ],
                    ),
                  ),
                ),
              ),

            // ==================== AUTOMATIC ATTENDANCE RESULT CARD ====================
            if (_lastResultStudent != null)
              Padding(
                padding: const EdgeInsets.symmetric(horizontal: 16),
                child: Card(
                  color: Colors.white,
                  elevation: 6,
                  shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(16),
                    side: BorderSide(color: outcomeColor, width: 2),
                  ),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Container(
                        width: double.infinity,
                        padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 10),
                        decoration: BoxDecoration(
                          color: outcomeColor,
                          borderRadius: const BorderRadius.vertical(top: Radius.circular(14)),
                        ),
                        child: Row(
                          children: [
                            Icon(_outcomeIcon(_lastOutcomeStatus), color: Colors.white, size: 20),
                            const SizedBox(width: 8),
                            Expanded(
                              child: Text(
                                _lastOutcomeMessage ?? 'Attendance Recorded',
                                style: const TextStyle(color: Colors.white, fontWeight: FontWeight.bold, fontSize: 13),
                              ),
                            ),
                          ],
                        ),
                      ),
                      Padding(
                        padding: const EdgeInsets.all(16),
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Row(
                              mainAxisAlignment: MainAxisAlignment.spaceBetween,
                              children: [
                                Expanded(
                                  child: Text(
                                    _lastResultStudent!['name'] ?? '',
                                    style: const TextStyle(fontSize: 20, fontWeight: FontWeight.bold, color: Color(0xFF0F172A)),
                                  ),
                                ),
                                if (_lastMatchConfidence != null)
                                  Container(
                                    padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
                                    decoration: BoxDecoration(color: Colors.green.shade100, borderRadius: BorderRadius.circular(8)),
                                    child: Text(
                                      '${(_lastMatchConfidence! * 100).toStringAsFixed(1)}% Match',
                                      style: TextStyle(color: Colors.green.shade900, fontWeight: FontWeight.bold, fontSize: 12),
                                    ),
                                  ),
                              ],
                            ),
                            const SizedBox(height: 6),
                            Text(
                              'Roll: ${_lastResultStudent!['rollNo'] ?? _lastResultStudent!['roll_number']} • ${_lastResultStudent!['campus_code'] ?? 'HIT'} • Hostel ${_lastResultStudent!['hostel_code'] ?? 'A'}${(_lastResultStudent!['room_number'] ?? '').toString().isNotEmpty ? ' • Room ${_lastResultStudent!['room_number']}' : ''}',
                              style: const TextStyle(fontSize: 14, color: Color(0xFF475569), fontWeight: FontWeight.w600),
                            ),
                            const SizedBox(height: 2),
                            Text(
                              '${_lastResultStudent!['department']} • ${_lastResultStudent!['academic_year']} • Meal: $_selectedMeal',
                              style: TextStyle(color: Colors.grey.shade600, fontSize: 13),
                            ),
                          ],
                        ),
                      ),
                    ],
                  ),
                ),
              ),

            // ==================== MANUAL ATTENDANCE SEARCH FALLBACK ====================
            Padding(
              padding: const EdgeInsets.all(16),
              child: ExpansionTile(
                title: const Text('Manual Student Lookup & Fallback', style: TextStyle(fontWeight: FontWeight.bold)),
                subtitle: const Text('Use only if face verification cannot proceed'),
                children: [
                  TextField(
                    controller: _manualSearchController,
                    decoration: const InputDecoration(hintText: 'Search by student name or roll number...', prefixIcon: Icon(Icons.search), border: OutlineInputBorder()),
                    onChanged: _filterStudentsList,
                  ),
                  const SizedBox(height: 12),
                  SizedBox(
                    height: 220,
                    child: _filteredStudents.isEmpty
                        ? const Center(child: Text('No students found in offline database.'))
                        : ListView.builder(
                            itemCount: _filteredStudents.length,
                            itemBuilder: (context, idx) {
                              final st = _filteredStudents[idx];
                              return ListTile(
                                leading: const CircleAvatar(child: Icon(Icons.person)),
                                title: Text(st['name'] ?? ''),
                                subtitle: Text('Roll: ${st['rollNo'] ?? st['roll_number']} • Hostel ${st['hostel_code']}${(st['room_number'] ?? '').toString().isNotEmpty ? ' • Room ${st['room_number']}' : ''}'),
                                trailing: ElevatedButton(
                                  onPressed: () => _markAttendanceAutomatically(st, matchScore: null, method: 'Manual'),
                                  child: const Text('Mark'),
                                ),
                              );
                            },
                          ),
                  ),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }
}
