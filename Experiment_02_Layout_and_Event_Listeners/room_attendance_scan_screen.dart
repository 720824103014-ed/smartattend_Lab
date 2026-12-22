import 'dart:async';
import 'dart:io';
import 'dart:typed_data';

import 'package:camera/camera.dart';
import 'package:face_detection_tflite/face_detection_tflite.dart' as face_tflite;
import 'package:flutter/material.dart';
import 'package:flutter_litert/flutter_litert.dart' show rotationForFrame;
import 'package:uuid/uuid.dart';

import '../face_embedding_service.dart';
import '../services/room_attendance_api_service.dart';
import '../services/room_sync_service.dart';
import '../services/sync_service.dart';
import '../widgets/threshold_settings_dialog.dart';

class RoomAttendanceScanScreen extends StatefulWidget {
  final Map<String, dynamic> hostel;
  final Map<String, dynamic> floor;
  final Map<String, dynamic> room;

  const RoomAttendanceScanScreen({
    super.key,
    required this.hostel,
    required this.floor,
    required this.room,
  });

  @override
  State<RoomAttendanceScanScreen> createState() => _RoomAttendanceScanScreenState();
}

class _RoomAttendanceScanScreenState extends State<RoomAttendanceScanScreen> {
  CameraController? _cameraController;
  face_tflite.FaceDetector? _faceDetector;
  FaceEmbeddingService? _embeddingService;

  bool _cameraReady = false;
  String? _cameraError;
  bool _isScanning = false;
  bool _isCaptureInFlight = false;
  bool _isDisposing = false;
  bool _flashOn = false;
  bool _screenFillLightOn = false;
  bool _isLowLight = false;
  double _currentExposureOffset = 0.0;
  double _minExposureOffset = 0.0;
  double _maxExposureOffset = 0.0;
  bool _showManualFallback = false;
  double? _lastUnsureScore;
  CameraImage? _latestCameraImage;
  DateTime? _latestFrameAt;
  String _statusMessage = 'Initializing rear camera...';

  int? _sessionId;
  final String _sessionType = 'Night';
  Map<String, dynamic>? _summary;
  List<Map<String, dynamic>> _roomAssignedStudents = [];

  String? _bannerText;
  Color _bannerColor = Colors.blueGrey;
  Map<String, dynamic>? _lastStudentInfo;

  @override
  void initState() {
    super.initState();
    _initRoomSessionAndRearCamera();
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
    _embeddingService?.close();
    super.dispose();
  }

  Future<void> _initRoomSessionAndRearCamera() async {
    _embeddingService = FaceEmbeddingService();
    try {
      // 1. Start session on backend (or continue offline if unreachable)
      try {
        final sess = await RoomAttendanceApiService.startSession(
          roomId: widget.room['id'] as int,
          sessionType: _sessionType,
        );
        _sessionId = sess['session_id'] as int?;
        _summary = sess;
      } catch (_) {
        _statusMessage = 'Offline mode: scans will queue locally.';
      }

      // 2. MANDATORY REAR CAMERA SELECTION (NEVER FALL BACK TO FRONT)
      final allCameras = await availableCameras();
      final rearCameras = allCameras
          .where((c) => c.lensDirection == CameraLensDirection.back)
          .toList();
      if (rearCameras.isEmpty) {
        if (mounted) {
          setState(() {
            _cameraError = 'No rear camera (CameraLensDirection.back) found on this device. Room Attendance requires the rear camera.';
            _statusMessage = _cameraError!;
          });
        }
        return;
      }

      final rearCam = rearCameras.first;
      final controller = CameraController(
        rearCam,
        ResolutionPreset.medium,
        enableAudio: false,
        imageFormatGroup: Platform.isAndroid
            ? ImageFormatGroup.yuv420
            : (Platform.isIOS ? ImageFormatGroup.bgra8888 : null),
      );
      _cameraController = controller;
      await controller.initialize();
      if (Platform.isAndroid || Platform.isIOS) {
        try {
          _minExposureOffset = await controller.getMinExposureOffset();
          _maxExposureOffset = await controller.getMaxExposureOffset();
        } catch (_) {
          _minExposureOffset = 0.0;
          _maxExposureOffset = 0.0;
        }
      }
      try {
        await controller.startImageStream((camImg) {
          _latestCameraImage = camImg;
          _latestFrameAt = DateTime.now();
        });
      } catch (_) {}

      _faceDetector = await face_tflite.FaceDetector.create(
        model: face_tflite.FaceDetectionModel.backCamera,
        minFaceSize: 0.12,
      );
      await _embeddingService!.loadArcFaceModel();

      if (SyncService.instance.cachedFaces.isEmpty) {
        try {
          await SyncService.instance.syncDownStudentsAndTemplates();
        } catch (_) {}
      }

      try {
        _roomAssignedStudents = await RoomAttendanceApiService.getRoomStudents(
          widget.room['id'] as int,
        );
      } catch (_) {}

      if (mounted) {
        setState(() {
          _cameraReady = true;
          _statusMessage = 'Rear camera ready. Point at student and tap Scan Face.';
        });
      }
    } catch (e) {
      if (mounted) {
        setState(() {
          _cameraError = 'Rear camera initialization failed: $e';
          _statusMessage = _cameraError!;
        });
      }
    }
  }

  Future<CanonicalFrame?> _captureCanonicalFrame() async {
    if (_isCaptureInFlight ||
        _isDisposing ||
        _cameraController == null ||
        !_cameraController!.value.isInitialized) {
      return null;
    }
    _isCaptureInFlight = true;
    try {
      final camImg = _latestCameraImage;
      final frameAt = _latestFrameAt;
      if (camImg != null &&
          frameAt != null &&
          DateTime.now().difference(frameAt).inMilliseconds < 600) {
        int rotDeg = 0;
        if (Platform.isAndroid || Platform.isIOS) {
          final rot = rotationForFrame(
            width: camImg.width,
            height: camImg.height,
            sensorOrientation: _cameraController!.description.sensorOrientation,
            isFrontCamera:
                _cameraController!.description.lensDirection ==
                CameraLensDirection.front,
            deviceOrientation: _cameraController!.value.deviceOrientation,
          );
          rotDeg = FacePreprocessor.rotationToDegrees(rot);
        }
        final canonical = FacePreprocessor.canonicalizeCameraImage(
          camImg,
          rotationDegrees: rotDeg,
          sourceLabel: 'roomAttendanceStream',
        );
        if (canonical != null && canonical.canonicalBytes.isNotEmpty) {
          return canonical;
        }
      }
      if (_cameraController!.value.isTakingPicture) return null;
      final photo = await _cameraController!.takePicture();
      final bytes = await photo.readAsBytes();
      if (bytes.isEmpty) {
        FacePreprocessor.logCaptureDiagnostics(
          stage: 'roomAttendanceTakePicture',
          filePath: photo.path,
          bytes: bytes,
          note: 'empty-file',
        );
        return null;
      }
      return FacePreprocessor.canonicalizeImageBytes(
        bytes,
        sourceLabel: 'roomAttendanceTakePicture',
        filePath: photo.path,
      );
    } finally {
      _isCaptureInFlight = false;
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
          setState(() => _statusMessage = 'Flash unavailable on this camera: $e');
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

  Future<void> _openThresholdSettings() async {
    final changed = await showWardenThresholdDialog(context);
    if (!changed || !mounted) return;
    final active = SyncService.instance.matchConfig.verifiedThreshold;
    setState(() {
      _statusMessage =
          'Threshold updated to ${active.toStringAsFixed(2)} (${(active * 100).round()}%)';
    });
  }

  void _setUnsureState(String reason, {double? bestScore}) {
    if (!mounted) return;
    setState(() {
      _showManualFallback = true;
      _lastUnsureScore = bestScore;
      _bannerText = 'IDENTITY NOT CONFIRMED — NOTHING MARKED';
      _bannerColor = Colors.orange.shade800;
      _lastStudentInfo = null;
      _statusMessage = reason;
    });
  }

  Future<void> _scanStudentFace() async {
    if (_isScanning ||
        !_cameraReady ||
        _cameraController == null ||
        _faceDetector == null ||
        _embeddingService == null) {
      return;
    }

    setState(() {
      _isScanning = true;
      _showManualFallback = false;
      _lastUnsureScore = null;
      _statusMessage = 'Starting 3-frame ArcFace verification...';
    });

    try {
      final cached = SyncService.instance.cachedFaces;
      final arcFaceReady = cached.where((s) => s.hasArcFace).toList();
      if (cached.isEmpty || arcFaceReady.isEmpty) {
        _setUnsureState(
          'No ArcFace 128-d templates cached. Sync templates or verify manually.',
        );
        return;
      }

      final matchCfg = SyncService.instance.matchConfig;
      final qualCfg = SyncService.instance.qualityConfig;
      final liveCfg = SyncService.instance.livenessConfig;
      final requiredFrames = matchCfg.requiredConsecutiveFrames;
      final maxAttempts = requiredFrames + 3;
      const int maxDecodeRetries = 3;
      int decodeErrors = 0;
      final tracker = ConsecutiveMatchTracker(requiredFrames: requiredFrames);
      final livenessFeatures = <FrameLivenessFeatures>[];
      ({Map<String, dynamic> student, double avgScore, double minMargin})? confirmed;
      String lastReason = 'Could not confirm identity cleanly.';
      double? lastScore;

      for (int attempt = 1; attempt <= maxAttempts; attempt++) {
        if (!mounted || _isDisposing) return;
        setState(() {
          _statusMessage =
              'Verifying frame ${tracker.currentCount + 1}/$requiredFrames (hold steady, blink slightly)...';
        });

        final canonical = await _captureCanonicalFrame();
        if (canonical == null || canonical.canonicalBytes.isEmpty) {
          tracker.reset();
          livenessFeatures.clear();
          decodeErrors++;
          lastReason =
              'Camera frame unreadable — retrying ($decodeErrors/$maxDecodeRetries)...';
          if (decodeErrors >= maxDecodeRetries) {
            lastReason =
                'Unable to read camera frames cleanly. Please retry or use Manual verification.';
            break;
          }
          await Future.delayed(const Duration(milliseconds: 220));
          continue;
        }

        final extraction = await _embeddingService!.processCanonicalFrame(
          canonical,
          detector: _faceDetector!,
          qualityConfig: qualCfg,
          livenessConfig: liveCfg,
          sourceLabel: 'roomAttendanceScan',
        );
        if (extraction.frameMeanLuma != null) {
          final lowNow = extraction.lowLightEnhanced ||
              extraction.frameMeanLuma! < FacePreprocessor.lowLightLumaThreshold;
          if (lowNow != _isLowLight) {
            _isLowLight = lowNow;
            unawaited(_adjustAutoExposure(lowNow));
          }
        }
        if (extraction.isDecodeError) {
          tracker.reset();
          livenessFeatures.clear();
          decodeErrors++;
          lastReason =
              'Camera frame unreadable — retrying ($decodeErrors/$maxDecodeRetries)...';
          if (decodeErrors >= maxDecodeRetries) {
            lastReason =
                'Unable to read camera frames cleanly. Please retry or use Manual verification.';
            break;
          }
          await Future.delayed(const Duration(milliseconds: 220));
          continue;
        }
        decodeErrors = 0;
        if (!extraction.ok || extraction.frame == null) {
          tracker.reset();
          livenessFeatures.clear();
          lastReason = extraction.failureReason ?? 'Face quality check failed.';
          await Future.delayed(const Duration(milliseconds: 220));
          continue;
        }

        final frame = extraction.frame!;
        final matchRes = _embeddingService!.matchEmbeddingFast(
          liveEmbedding: frame.embedding,
          gallery: SyncService.instance.fastGallery,
          verifiedThreshold: matchCfg.verifiedThreshold,
          singleCandidateThreshold: matchCfg.singleCandidateThreshold,
          ambiguousFloor: matchCfg.ambiguousFloor,
          minMargin: matchCfg.minMargin,
        );
        if (matchRes.bestScore > 0) lastScore = matchRes.bestScore;

        if (matchRes.decision != MatchDecision.verified ||
            matchRes.matchedStudent == null) {
          tracker.reset();
          livenessFeatures.clear();
          lastReason = matchRes.reason;
          await Future.delayed(const Duration(milliseconds: 90));
          continue;
        }

        final uuid = (matchRes.matchedStudent!['student_uuid'] ??
                matchRes.matchedStudent!['id'])
            .toString();
        if (tracker.currentCandidateUuid != null &&
            tracker.currentCandidateUuid != uuid) {
          livenessFeatures.clear();
        }
        livenessFeatures.add(frame.livenessFeatures);

        final res = tracker.recordMatch(
          studentUuid: uuid,
          student: matchRes.matchedStudent!,
          score: matchRes.bestScore,
          margin: matchRes.margin,
        );
        if (res != null) {
          confirmed = res;
          break;
        }

        await Future.delayed(const Duration(milliseconds: 90));
      }

      if (confirmed == null) {
        _setUnsureState(lastReason, bestScore: lastScore);
        return;
      }

      final livenessRes = LivenessChecker.verifyBurstLiveness(
        livenessFeatures,
        minTemporalMad: liveCfg.minTemporalMad,
        maxGlareFraction: liveCfg.maxGlareFraction,
        maxMoireRatio: liveCfg.maxMoireRatio,
      );
      if (!livenessRes.isLive) {
        _setUnsureState(livenessRes.reason, bestScore: confirmed.avgScore);
        return;
      }

      await _recordVerifiedStudent(
        confirmed.student,
        verificationMethod: 'Face Recognition',
        matchScore: confirmed.avgScore,
      );
    } catch (e) {
      FacePreprocessor.logCaptureDiagnostics(
        stage: 'roomAttendanceScanCatch',
        bytes: Uint8List(0),
        note: 'error:$e',
      );
      _setUnsureState(
        'Unable to read camera frames cleanly. Please retry or use Manual verification.',
      );
    } finally {
      if (mounted) setState(() => _isScanning = false);
    }
  }

  Future<void> _recordVerifiedStudent(
    Map<String, dynamic> student, {
    required String verificationMethod,
    required double? matchScore,
  }) async {
    final studentUuid =
        (student['student_uuid'] ?? student['id'] ?? '').toString();
    final eventUuid = const Uuid().v4();
    final now = DateTime.now().toUtc();
    final effectiveScore =
        verificationMethod == 'Manual' ? null : matchScore;

    try {
      if (_sessionId == null) {
        final sess = await RoomAttendanceApiService.startSession(
          roomId: widget.room['id'] as int,
          sessionType: _sessionType,
        );
        _sessionId = sess['session_id'] as int?;
      }
      final apiRes = await RoomAttendanceApiService.verifyStudent(
        sessionId: _sessionId!,
        eventUuid: eventUuid,
        studentUuid: studentUuid,
        verificationMethod: verificationMethod,
        matchScore: effectiveScore,
        verifiedAt: now,
      );
      final updatedSummary = await RoomAttendanceApiService.getSession(_sessionId!);

      final status = (apiRes['attendance_status'] ?? '').toString();
      final banner = (apiRes['display_banner'] ?? status).toString();
      final stuInfo = apiRes['student'] as Map<String, dynamic>?;

      if (mounted) {
        setState(() {
          _showManualFallback = false;
          _summary = updatedSummary;
          _bannerText = verificationMethod == 'Manual'
              ? '$banner (MANUAL VERIFIED)'
              : banner;
          _bannerColor =
              (status == 'PRESENT_CORRECT_ROOM' || status == 'MANUAL_VERIFIED')
                  ? Colors.green
                  : (status == 'PRESENT_MISMATCH' ||
                          status == 'OUTSIDE_HOSTEL_FLAG'
                      ? Colors.orange
                      : Colors.blueGrey);
          _lastStudentInfo = stuInfo ?? student;
          _statusMessage = _bannerText!;
        });
      }
    } catch (_) {
      await RoomSyncService.instance.enqueueEvent({
        'event_uuid': eventUuid,
        'session_id': _sessionId,
        'room_id': widget.room['id'],
        'session_date': DateTime.now().toIso8601String().substring(0, 10),
        'session_type': _sessionType,
        'student_uuid': studentUuid,
        'verification_method': verificationMethod,
        'match_score': effectiveScore,
        'verified_at': now.toIso8601String(),
      });
      final officialRoom = (student['room_number'] ?? '').toString();
      final targetRoom = (widget.room['room_number'] ?? '').toString();
      final isMatch = officialRoom == targetRoom;
      if (mounted) {
        setState(() {
          _showManualFallback = false;
          _bannerText = isMatch
              ? 'PRESENT – CORRECT ROOM ($verificationMethod • OFFLINE QUEUED)'
              : 'PRESENT – ROOM MISMATCH ($verificationMethod • OFFLINE QUEUED)';
          _bannerColor = isMatch ? Colors.green : Colors.orange;
          _lastStudentInfo = {
            ...student,
            'official_room': officialRoom,
            'observed_room': targetRoom,
          };
          _statusMessage = 'Saved offline ($verificationMethod) for sync.';
        });
      }
    }
  }

  Future<void> _openManualRoomVerifySheet() async {
    final assignedUuids = _roomAssignedStudents
        .map((s) => (s['student_uuid'] ?? '').toString())
        .where((s) => s.isNotEmpty)
        .toSet();
    final cachedAll = SyncService.instance.cachedFaces
        .where((s) => s.isActive)
        .map((e) => e.toMap())
        .toList();

    final cachedByUuid = {
      for (final c in SyncService.instance.cachedFaces) c.studentUuid: c,
    };
    final seenUuids = <String>{};
    final combined = <Map<String, dynamic>>[];
    for (final s in _roomAssignedStudents) {
      final u = (s['student_uuid'] ?? '').toString();
      if (u.isNotEmpty && seenUuids.add(u)) {
        final c = cachedByUuid[u];
        combined.add({
          ...s,
          '_isAssigned': true,
          '_needsReenroll': c?.needsArcFaceReenrollment ?? false,
        });
      }
    }
    for (final s in cachedAll) {
      final u = (s['student_uuid'] ?? '').toString();
      if (u.isNotEmpty && seenUuids.add(u)) {
        final c = cachedByUuid[u];
        combined.add({
          ...s,
          '_isAssigned': assignedUuids.contains(u),
          '_needsReenroll': c?.needsArcFaceReenrollment ?? false,
        });
      }
    }

    await showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      builder: (ctx) {
        String q = '';
        return StatefulBuilder(
          builder: (ctx, setModalState) {
            final filtered = q.isEmpty
                ? combined
                : combined.where((s) {
                    final n = (s['name'] ?? '').toString().toLowerCase();
                    final r = (s['roll_number'] ?? s['rollNo'] ?? '')
                        .toString()
                        .toLowerCase();
                    return n.contains(q.toLowerCase()) ||
                        r.contains(q.toLowerCase());
                  }).toList();
            return SafeArea(
              child: Padding(
                padding: EdgeInsets.only(
                  left: 16,
                  right: 16,
                  top: 16,
                  bottom: MediaQuery.of(ctx).viewInsets.bottom + 16,
                ),
                child: SizedBox(
                  height: MediaQuery.of(ctx).size.height * 0.68,
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      Text(
                        'Manual Room ${widget.room['room_number']} Verification',
                        style: const TextStyle(
                          fontSize: 17,
                          fontWeight: FontWeight.bold,
                        ),
                      ),
                      const SizedBox(height: 6),
                      const Text(
                        'Room occupants are listed first. Recorded strictly as Manual.',
                        style: TextStyle(fontSize: 12, color: Colors.black54),
                      ),
                      const SizedBox(height: 10),
                      TextField(
                        decoration: const InputDecoration(
                          hintText: 'Search student name or roll number...',
                          prefixIcon: Icon(Icons.search),
                          border: OutlineInputBorder(),
                        ),
                        onChanged: (v) => setModalState(() => q = v.trim()),
                      ),
                      const SizedBox(height: 10),
                      Expanded(
                        child: filtered.isEmpty
                            ? const Center(child: Text('No matching students.'))
                            : ListView.builder(
                                itemCount: filtered.length,
                                itemBuilder: (_, idx) {
                                  final st = filtered[idx];
                                  final isAssigned = st['_isAssigned'] == true;
                                  final needsReenroll = st['_needsReenroll'] == true;
                                  return ListTile(
                                    leading: CircleAvatar(
                                      backgroundColor: isAssigned
                                          ? Colors.green.shade100
                                          : Colors.orange.shade100,
                                      child: Icon(
                                        Icons.person,
                                        color: isAssigned
                                            ? Colors.green.shade800
                                            : Colors.orange.shade800,
                                      ),
                                    ),
                                    title: Text((st['name'] ?? '').toString()),
                                    subtitle: Text(
                                      'Roll: ${st['roll_number'] ?? st['rollNo'] ?? ''} • Room: ${st['room_number'] ?? 'N/A'}${isAssigned ? ' (Assigned)' : ' (Visitor)'}${needsReenroll ? ' • Needs ArcFace' : ''}',
                                    ),
                                    trailing: ElevatedButton(
                                      onPressed: () async {
                                        Navigator.of(ctx).pop();
                                        await _recordVerifiedStudent(
                                          st,
                                          verificationMethod: 'Manual',
                                          matchScore: null,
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

  Future<void> _logUnknownIntruder() async {
    final eventUuid = const Uuid().v4();
    final now = DateTime.now().toUtc();
    try {
      if (_sessionId != null) {
        await RoomAttendanceApiService.verifyStudent(
          sessionId: _sessionId!,
          eventUuid: eventUuid,
          studentUuid: null,
          verificationMethod: 'Unknown Rejected',
          matchScore: _lastUnsureScore ?? 0.0,
          verifiedAt: now,
        );
        _summary = await RoomAttendanceApiService.getSession(_sessionId!);
      } else {
        await RoomSyncService.instance.enqueueEvent({
          'event_uuid': eventUuid,
          'session_id': _sessionId,
          'room_id': widget.room['id'],
          'session_date': DateTime.now().toIso8601String().substring(0, 10),
          'session_type': _sessionType,
          'student_uuid': null,
          'verification_method': 'Unknown Rejected',
          'match_score': _lastUnsureScore ?? 0.0,
          'verified_at': now.toIso8601String(),
        });
      }
      if (mounted) {
        setState(() {
          _showManualFallback = false;
          _bannerText = 'LOGGED AS UNKNOWN PERSON';
          _bannerColor = Colors.red;
          _statusMessage = 'Unknown intruder alert recorded.';
        });
      }
    } catch (e) {
      if (mounted) setState(() => _statusMessage = 'Failed logging unknown: $e');
    }
  }

  Future<void> _finalizeSession() async {
    if (_sessionId != null) {
      try {
        final finalSum = await RoomAttendanceApiService.finalizeSession(_sessionId!);
        _summary = finalSum;
      } catch (_) {}
    }
    if (!mounted) return;
    await showDialog(
      context: context,
      builder: (_) => AlertDialog(
        title: Text('Room ${widget.room['room_number']} Summary'),
        content: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text('Assigned: ${_summary?['total_assigned'] ?? widget.room['assigned_count'] ?? 0}'),
            Text('Verified Present: ${_summary?['verified_present'] ?? 0}'),
            Text('Not Yet Verified: ${_summary?['not_yet_verified'] ?? 0}'),
            Text('Visitors (Other Rooms): ${_summary?['visitors_from_other_rooms'] ?? 0}'),
            Text('Unknown / Rejected: ${_summary?['unknown_rejected_scans'] ?? 0}'),
            Text('Status: ${_summary?['session_status'] ?? 'Offline Queued'}'),
          ],
        ),
        actions: [
          ElevatedButton(
            onPressed: () => Navigator.of(context).pop(),
            child: const Text('Done'),
          ),
        ],
      ),
    );
    if (mounted) Navigator.of(context).pop();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        backgroundColor: const Color(0xFF1E3A8A),
        foregroundColor: Colors.white,
        title: Text('${widget.hostel['hostel_name']} • Room ${widget.room['room_number']} (Rear Cam)'),
        actions: [
          IconButton(
            icon: const Icon(Icons.tune),
            tooltip: 'Adjust Match Threshold',
            onPressed: _openThresholdSettings,
          ),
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
        ],
      ),
      body: Column(
        children: [
          // Rear Camera Preview
          Expanded(
            flex: 5,
            child: Container(
              width: double.infinity,
              decoration: BoxDecoration(
                color: _screenFillLightOn ? Colors.white : Colors.black,
                border: _screenFillLightOn
                    ? Border.all(color: Colors.white, width: 28)
                    : null,
              ),
              child: Stack(
                fit: StackFit.expand,
                children: [
                  _cameraError != null
                      ? Center(
                          child: Padding(
                            padding: const EdgeInsets.all(24),
                            child: Text(_cameraError!, style: const TextStyle(color: Colors.redAccent), textAlign: TextAlign.center),
                          ),
                        )
                      : (_cameraReady && _cameraController != null)
                          ? CameraPreview(_cameraController!)
                          : const Center(child: CircularProgressIndicator(color: Colors.white)),
                  if (_isLowLight && _cameraReady)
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
                  if (_cameraReady)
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
          ),

          // Status, Banner & Controls
          Expanded(
            flex: 4,
            child: SingleChildScrollView(
              padding: const EdgeInsets.all(16),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  if (_bannerText != null)
                    Container(
                      padding: const EdgeInsets.all(12),
                      margin: const EdgeInsets.only(bottom: 10),
                      decoration: BoxDecoration(
                        color: _bannerColor.withValues(alpha: 0.14),
                        borderRadius: BorderRadius.circular(10),
                        border: Border.all(color: _bannerColor),
                      ),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(_bannerText!, style: TextStyle(fontWeight: FontWeight.bold, fontSize: 15, color: _bannerColor)),
                          if (_lastStudentInfo != null) ...[
                            const SizedBox(height: 4),
                            Text('${_lastStudentInfo!['name'] ?? ''} (${_lastStudentInfo!['student_id'] ?? _lastStudentInfo!['roll_number'] ?? ''})'),
                            Text(
                              'Official Room: ${_lastStudentInfo!['official_room'] ?? _lastStudentInfo!['room_number'] ?? 'N/A'}  |  Detected Room: ${_lastStudentInfo!['observed_room'] ?? widget.room['room_number']}',
                              style: const TextStyle(fontSize: 12, fontWeight: FontWeight.w600),
                            ),
                          ],
                        ],
                      ),
                    ),
                  Text(_statusMessage, style: const TextStyle(fontWeight: FontWeight.w600)),
                  const SizedBox(height: 10),
                  if (_showManualFallback) ...[
                    Row(
                      children: [
                        Expanded(
                          child: ElevatedButton.icon(
                            style: ElevatedButton.styleFrom(
                              backgroundColor: const Color(0xFF0F766E),
                              foregroundColor: Colors.white,
                            ),
                            onPressed: _isScanning ? null : _openManualRoomVerifySheet,
                            icon: const Icon(Icons.edit_note),
                            label: const Text('Manual Verify'),
                          ),
                        ),
                        const SizedBox(width: 8),
                        Expanded(
                          child: OutlinedButton.icon(
                            style: OutlinedButton.styleFrom(
                              foregroundColor: Colors.red.shade700,
                            ),
                            onPressed: _isScanning ? null : _logUnknownIntruder,
                            icon: const Icon(Icons.person_off),
                            label: const Text('Log Unknown'),
                          ),
                        ),
                      ],
                    ),
                    const SizedBox(height: 10),
                  ],
                  if (_summary != null)
                    Text(
                      'Assigned: ${_summary!['total_assigned']} • Present: ${_summary!['verified_present']} • Visitors: ${_summary!['visitors_from_other_rooms']} • Unknown: ${_summary!['unknown_rejected_scans']}',
                      style: const TextStyle(fontSize: 12, color: Color(0xFF475569)),
                    ),
                  const SizedBox(height: 14),
                  SizedBox(
                    height: 48,
                    child: ElevatedButton.icon(
                      style: ElevatedButton.styleFrom(backgroundColor: const Color(0xFF1E3A8A), foregroundColor: Colors.white),
                      onPressed: (_cameraReady && !_isScanning) ? _scanStudentFace : null,
                      icon: const Icon(Icons.camera_rear),
                      label: Text(_isScanning ? 'Verifying...' : 'Scan Student Face'),
                    ),
                  ),
                  const SizedBox(height: 10),
                  SizedBox(
                    height: 44,
                    child: OutlinedButton.icon(
                      onPressed: _finalizeSession,
                      icon: const Icon(Icons.check_circle_outline),
                      label: const Text('END ROOM ATTENDANCE'),
                    ),
                  ),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }
}
