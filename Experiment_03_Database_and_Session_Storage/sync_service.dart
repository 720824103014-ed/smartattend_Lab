import 'dart:async';
import 'dart:convert';

import 'package:drift/drift.dart';
import 'package:flutter/foundation.dart';
import 'package:hive_flutter/hive_flutter.dart';
import 'package:uuid/uuid.dart';

import '../database/app_database.dart';
import '../face_embedding_service.dart';
import 'api_service.dart';

class CachedStudentFace {
  final String studentUuid;
  final String name;
  final String rollNumber;
  final String campusCode;
  final String hostelCode;
  final String roomNumber;
  final String department;
  final String academicYear;
  final int year;
  final bool isActive;
  final List<double>? embedding;
  final List<List<double>> arcfaceEmbeddings;
  final List<double>? legacyEmbedding;

  const CachedStudentFace({
    required this.studentUuid,
    required this.name,
    required this.rollNumber,
    required this.campusCode,
    required this.hostelCode,
    required this.roomNumber,
    required this.department,
    required this.academicYear,
    required this.year,
    required this.isActive,
    required this.embedding,
    this.arcfaceEmbeddings = const [],
    this.legacyEmbedding,
  });

  bool get hasArcFace => arcfaceEmbeddings.isNotEmpty;
  bool get hasLegacyOnly => arcfaceEmbeddings.isEmpty && legacyEmbedding != null;
  bool get needsArcFaceReenrollment => isActive && arcfaceEmbeddings.isEmpty;

  Map<String, dynamic> toMap() => {
        'student_uuid': studentUuid,
        'id': studentUuid,
        'name': name,
        'rollNo': rollNumber,
        'roll_number': rollNumber,
        'campus_code': campusCode,
        'college': campusCode,
        'hostel_code': hostelCode,
        'room_number': roomNumber,
        'department': department,
        'academic_year': academicYear,
        'year': year.toString(),
        'is_active': isActive,
        'embedding': embedding,
        'arcface_embeddings': arcfaceEmbeddings,
        'legacy_embedding': legacyEmbedding,
      };
}

class SyncService {
  static final SyncService instance = SyncService._internal();
  SyncService._internal();

  final AppDatabase _db = AppDatabase();
  Timer? _autoSyncTimer;
  bool _isSyncing = false;
  final Set<String> _inFlightMealKeys = {};
  List<CachedStudentFace> _memoryFaceCache = [];
  FastArcFaceGallery _fastGallery = FastArcFaceGallery.empty;
  FaceMatchConfig _serverMatchConfig = FaceMatchConfig.productionDefault;
  FaceMatchConfig _matchConfig = FaceMatchConfig.productionDefault;
  FaceQualityConfig _qualityConfig = FaceQualityConfig.standard;
  LivenessConfig _livenessConfig = LivenessConfig.standard;
  double? _wardenThresholdOverride;

  List<CachedStudentFace> get cachedFaces => _memoryFaceCache;
  FastArcFaceGallery get fastGallery => _fastGallery;
  FaceMatchConfig get matchConfig => _matchConfig;
  FaceMatchConfig get serverMatchConfig => _serverMatchConfig;
  double? get wardenThresholdOverride => _wardenThresholdOverride;
  FaceQualityConfig get qualityConfig => _qualityConfig;
  LivenessConfig get livenessConfig => _livenessConfig;

  void initialize() {
    // Load SQLite face cache immediately for instant offline recognition
    loadFaceCacheFromSqlite();

    // Auto-sync unsynced SQLite meal logs every 15 seconds
    _autoSyncTimer?.cancel();
    _autoSyncTimer = Timer.periodic(const Duration(seconds: 15), (_) {
      flushOfflineAttendance();
    });
  }

  void dispose() {
    _autoSyncTimer?.cancel();
    _db.close();
  }

  void _applyBiometricConfigMap(Map<String, dynamic> cfg) {
    _serverMatchConfig = FaceMatchConfig.fromJson(cfg);
    _matchConfig = _wardenThresholdOverride != null
        ? _serverMatchConfig.withThresholdOverride(_wardenThresholdOverride!)
        : _serverMatchConfig;
    _qualityConfig = FaceQualityConfig.fromJson(cfg);
    _livenessConfig = LivenessConfig.fromJson(cfg);
  }

  Future<void> setWardenThresholdOverride(double? threshold) async {
    final normalized = threshold?.clamp(0.50, 0.95);
    _wardenThresholdOverride = normalized;
    _matchConfig = normalized != null
        ? _serverMatchConfig.withThresholdOverride(normalized)
        : _serverMatchConfig;
    try {
      final box = Hive.isBoxOpen('sync_meta')
          ? Hive.box('sync_meta')
          : await Hive.openBox('sync_meta');
      if (normalized == null) {
        await box.delete('warden_threshold_override');
      } else {
        await box.put('warden_threshold_override', normalized);
      }
    } catch (_) {}
  }

  Future<void> _loadSavedBiometricConfig() async {
    try {
      final box = Hive.isBoxOpen('sync_meta')
          ? Hive.box('sync_meta')
          : await Hive.openBox('sync_meta');
      final savedOverride = box.get('warden_threshold_override');
      if (savedOverride is num) {
        _wardenThresholdOverride = savedOverride.toDouble().clamp(0.50, 0.95);
      }
      final raw = box.get('biometric_config')?.toString();
      if (raw != null && raw.isNotEmpty) {
        final decoded = jsonDecode(raw);
        if (decoded is Map) {
          _applyBiometricConfigMap(Map<String, dynamic>.from(decoded));
          return;
        }
      }
      if (_wardenThresholdOverride != null) {
        _matchConfig =
            _serverMatchConfig.withThresholdOverride(_wardenThresholdOverride!);
      }
    } catch (_) {}
  }

  // -----------------------------------------------------------------------
  // SQLITE IN-MEMORY CACHE FOR FAST FACE RETRIEVAL
  // -----------------------------------------------------------------------
  Future<List<CachedStudentFace>> loadFaceCacheFromSqlite() async {
    await _loadSavedBiometricConfig();
    try {
      final rows = await _db.getAllStudents();
      final list = <CachedStudentFace>[];
      for (final s in rows) {
        List<double>? emb;
        final arcfaceList = <List<double>>[];
        List<double>? legacyEmb;
        if (s.embedding != null && s.embedding!.isNotEmpty) {
          try {
            final decoded = jsonDecode(s.embedding!);
            if (decoded is Map) {
              final rawArc = decoded['arcface'];
              if (rawArc is List) {
                for (final item in rawArc) {
                  if (item is List && item.isNotEmpty) {
                    arcfaceList.add(item.map((e) => (e as num).toDouble()).toList());
                  }
                }
              }
              final rawLegacy = decoded['legacy'];
              if (rawLegacy is List && rawLegacy.isNotEmpty) {
                legacyEmb = rawLegacy.map((e) => (e as num).toDouble()).toList();
              }
              emb = arcfaceList.isNotEmpty ? arcfaceList.first : legacyEmb;
            } else if (decoded is List) {
              final vec = decoded.map((e) => (e as num).toDouble()).toList();
              emb = vec;
              if (vec.length == 128) {
                arcfaceList.add(vec);
              } else {
                legacyEmb = vec;
              }
            }
          } catch (_) {}
        }
        list.add(
          CachedStudentFace(
            studentUuid: s.studentUuid,
            name: s.name,
            rollNumber: s.rollNumber,
            campusCode: s.college ?? 'HIT',
            hostelCode: s.hostelCode ?? '',
            roomNumber: s.roomNumber ?? '',
            department: s.department ?? '',
            academicYear: s.academicYear ?? 'Year ${s.year ?? 1}',
            year: s.year ?? 1,
            isActive: s.isActive,
            embedding: emb,
            arcfaceEmbeddings: arcfaceList,
            legacyEmbedding: legacyEmb,
          ),
        );
      }
      _memoryFaceCache = list;
      _fastGallery = FastArcFaceGallery.fromMaps(list.map((e) => e.toMap()));
      return list;
    } catch (e) {
      debugPrint('SQLITE CACHE LOAD ERROR: $e');
      return _memoryFaceCache;
    }
  }

  // -----------------------------------------------------------------------
  // DOWNLOAD: Single-Trip Delta/Full Sync -> SQLite
  // -----------------------------------------------------------------------
  static String? _mergeEmbeddingJson({
    String? existingJson,
    required List<List<double>> newArcFace,
    required List<double>? newLegacy,
  }) {
    if (newArcFace.isEmpty && newLegacy == null) {
      return existingJson;
    }

    List<dynamic> mergedArc = newArcFace;
    List<dynamic>? mergedLegacy = newLegacy;

    if (existingJson != null && existingJson.isNotEmpty) {
      try {
        final decoded = jsonDecode(existingJson);
        if (decoded is Map) {
          if (newArcFace.isEmpty && decoded['arcface'] is List) {
            mergedArc = List<dynamic>.from(decoded['arcface'] as List);
          }
          if (newLegacy == null && decoded['legacy'] is List) {
            mergedLegacy = List<dynamic>.from(decoded['legacy'] as List);
          }
        } else if (decoded is List) {
          if (newLegacy == null && decoded.length != 128) {
            mergedLegacy = decoded;
          } else if (newArcFace.isEmpty && decoded.length == 128) {
            mergedArc = [decoded];
          }
        }
      } catch (_) {}
    }

    return jsonEncode({
      'arcface': mergedArc,
      if (mergedLegacy != null) 'legacy': mergedLegacy,
    });
  }

  static List<double>? _decodeTemplateVector(Map t) {
    final b64 = t['embedding_b64']?.toString();
    if (b64 != null && b64.isNotEmpty) {
      final rawBytes = base64Decode(b64);
      final bd = ByteData.sublistView(rawBytes);
      final count = rawBytes.lengthInBytes ~/ 4;
      if (count > 0) {
        return List<double>.generate(
          count,
          (i) => bd.getFloat32(i * 4, Endian.little),
        );
      }
    }
    final emb = t['embedding'];
    if (emb is List && emb.isNotEmpty) {
      return emb.map((e) => (e as num).toDouble()).toList();
    }
    return null;
  }

  Future<Map<String, int>> syncDownStudentsAndTemplates({
    bool fullSync = false,
    int pageSize = 500,
  }) async {
    try {
      final metaBox = Hive.isBoxOpen('sync_meta')
          ? Hive.box('sync_meta')
          : await Hive.openBox('sync_meta');
      final lastSyncRaw = metaBox.get('last_students_sync')?.toString();
      final lastSyncTime =
          lastSyncRaw != null ? DateTime.tryParse(lastSyncRaw) : null;
      final existingStudents = await _db.getAllStudents();

      final bool runFullSync =
          fullSync || lastSyncTime == null || existingStudents.isEmpty;

      final rawStudents = <dynamic>[];
      final rawTemplates = <dynamic>[];
      final rawTodayAttendance = <dynamic>[];
      String? serverTime;
      Map<String, dynamic>? bioCfgMap;

      int offset = 0;
      while (true) {
        final bundle = await ApiService.syncBundle(
          since: runFullSync ? null : lastSyncTime,
          offset: offset,
          limit: pageSize,
          compact: true,
        );

        serverTime ??= bundle['server_time']?.toString();
        if (bioCfgMap == null && bundle['biometric_config'] is Map) {
          bioCfgMap = Map<String, dynamic>.from(bundle['biometric_config'] as Map);
        }
        rawStudents.addAll((bundle['students'] as List?) ?? const []);
        rawTemplates.addAll((bundle['templates'] as List?) ?? const []);
        if (offset == 0) {
          rawTodayAttendance.addAll((bundle['today_attendance'] as List?) ?? const []);
        }

        final hasMore = bundle['has_more'] == true;
        if (!hasMore) break;
        final nextOffset = (bundle['next_offset'] as num?)?.toInt();
        if (nextOffset == null || nextOffset <= offset) break;
        offset = nextOffset;
      }

      final arcfaceByStudent = <String, List<List<double>>>{};
      final legacyByStudent = <String, List<double>>{};
      for (final t in rawTemplates) {
        if (t is! Map) continue;
        final uuid = t['student_uuid']?.toString();
        if (uuid == null) continue;
        final vec = _decodeTemplateVector(t);
        if (vec == null || vec.isEmpty) continue;
        final dim = (t['embedding_dimension'] as num?)?.toInt() ?? vec.length;
        if (dim == 128) {
          arcfaceByStudent.putIfAbsent(uuid, () => []).add(vec);
        } else {
          legacyByStudent[uuid] = vec;
        }
      }

      final existingByUuid = {
        for (final s in existingStudents) s.studentUuid: s,
      };
      final studentEntries = <StudentsCompanion>[];
      final updatedStudentUuids = <String>{};
      int templatesUpdated = 0;

      for (final item in rawStudents) {
        if (item is! Map) continue;
        final s = Map<String, dynamic>.from(item);
        final uuid = s['student_uuid']?.toString() ?? '';
        if (uuid.isEmpty) continue;

        updatedStudentUuids.add(uuid);
        final arcList = arcfaceByStudent[uuid] ?? const [];
        final legacyVec = legacyByStudent[uuid];
        if (arcList.isNotEmpty || legacyVec != null) {
          templatesUpdated++;
        }

        final existingEmbedding =
            runFullSync ? null : existingByUuid[uuid]?.embedding;
        final embJson = _mergeEmbeddingJson(
          existingJson: existingEmbedding,
          newArcFace: arcList,
          newLegacy: legacyVec,
        );

        studentEntries.add(
          StudentsCompanion.insert(
            studentUuid: uuid,
            name: s['name']?.toString() ?? '',
            rollNumber: s['roll_number']?.toString() ?? '',
            college: Value(
              s['campus_code']?.toString() ?? s['college']?.toString(),
            ),
            hostelCode: Value(s['hostel_code']?.toString()),
            hostelId: Value(s['hostel_id'] as int?),
            roomNumber: Value(s['room_number']?.toString()),
            department: Value(s['department']?.toString()),
            academicYear: Value(s['academic_year']?.toString()),
            year: Value(s['year'] as int?),
            embedding: Value(embJson),
            isActive: Value(s['is_active'] as bool? ?? true),
            updatedAt: Value(DateTime.now().toUtc()),
          ),
        );
      }

      if (runFullSync) {
        await _db.replaceAllStudents(studentEntries);
      } else {
        if (studentEntries.isNotEmpty) {
          await _db.upsertStudentsBatch(studentEntries);
        }
        // Apply template-only changes for students whose profile row was unchanged
        final templateOnlyUuids = {
          ...arcfaceByStudent.keys,
          ...legacyByStudent.keys,
        }.where((uuid) => !updatedStudentUuids.contains(uuid));
        for (final uuid in templateOnlyUuids) {
          final merged = _mergeEmbeddingJson(
            existingJson: existingByUuid[uuid]?.embedding,
            newArcFace: arcfaceByStudent[uuid] ?? const [],
            newLegacy: legacyByStudent[uuid],
          );
          if (merged != null) {
            templatesUpdated++;
            await _db.updateStudentEmbedding(uuid, merged);
          }
        }
      }

      // Sync today's attendance into SQLite so duplicate meals are blocked immediately
      final todayEntries = <MealLogsCompanion>[];
      for (final item in rawTodayAttendance) {
        if (item is! Map) continue;
        final a = Map<String, dynamic>.from(item);
        final studentUuid = a['student_uuid']?.toString() ?? '';
        final meal = a['meal']?.toString() ?? '';
        final dateStr = a['date']?.toString() ?? '';
        if (studentUuid.isEmpty || meal.isEmpty || dateStr.isEmpty) continue;

        todayEntries.add(
          MealLogsCompanion.insert(
            attendanceUuid: Value(a['attendance_uuid']?.toString()),
            studentUuid: studentUuid,
            name: a['name']?.toString() ?? '',
            rollNumber: a['roll_number']?.toString() ?? '',
            college: Value(a['campus_code']?.toString()),
            hostelCode: Value(a['hostel_code']?.toString()),
            department: Value(a['department']?.toString()),
            year: Value(a['year'] as int?),
            meal: meal,
            date: dateStr,
            timestamp: DateTime.tryParse(a['timestamp']?.toString() ?? '') ??
                DateTime.now().toUtc(),
            verificationMethod: Value(
              a['verification_method']?.toString() ?? 'Face Recognition',
            ),
            matchScore: Value((a['match_score'] as num?)?.toDouble()),
            isSynced: const Value(true),
          ),
        );
      }
      await _db.upsertSyncedMealLogs(todayEntries);

      await metaBox.put(
        'last_students_sync',
        (serverTime != null && DateTime.tryParse(serverTime) != null)
            ? serverTime
            : DateTime.now().toUtc().toIso8601String(),
      );

      if (bioCfgMap != null) {
        _applyBiometricConfigMap(bioCfgMap);
        await metaBox.put('biometric_config', jsonEncode(bioCfgMap));
      }

      await loadFaceCacheFromSqlite();

      debugPrint(
        'SQLITE ${runFullSync ? "FULL" : "DELTA"} SYNC COMPLETED: '
        '${studentEntries.length} students, $templatesUpdated face embeddings.',
      );
      return {
        'students': studentEntries.length,
        'templates': templatesUpdated,
      };
    } catch (e) {
      debugPrint('SQLITE SYNC DOWN ERROR: $e');
      rethrow;
    }
  }

  // -----------------------------------------------------------------------
  // UPLOAD: Mark Attendance in SQLite + Sync to Central Backend
  // -----------------------------------------------------------------------
  Future<Map<String, dynamic>> recordMealAttendance({
    required String studentUuid,
    required String name,
    required String rollNumber,
    required String meal,
    required String date,
    String? campusCode,
    String? hostelCode,
    String? department,
    int? year,
    String verificationMethod = 'Face Recognition',
    double? matchScore,
    String? deviceId,
    bool optimisticUpload = false,
    void Function(String status, String message)? onBackgroundUploadComplete,
  }) async {
    // 0. Guard against concurrent taps / auto-flush on the same meal key
    final mealKey = '${studentUuid}_${date}_$meal';
    if (_inFlightMealKeys.contains(mealKey)) {
      return {
        'status': 'duplicate',
        'message': 'Attendance is already being recorded for $name ($meal).',
      };
    }
    _inFlightMealKeys.add(mealKey);
    var delegatedToBackground = false;

    try {
      // 1. Fast local SQLite duplicate check (student_uuid + date + meal)
      final existing = await _db.findMealLog(
        studentUuid: studentUuid,
        date: date,
        meal: meal,
      );
      if (existing != null) {
        return {
          'status': 'duplicate',
          'message': 'Attendance already marked for this meal ($meal).',
        };
      }

      final attUuid = const Uuid().v4();
      final now = DateTime.now().toUtc();
      final effectiveScore =
          verificationMethod == 'Manual' ? null : matchScore;

      // 2. Save locally in SQLite first (isSynced = false).
      // If another row won the primary-key race, insertOrIgnore returns 0.
      final inserted = await _db.insertMealLog(
        MealLogsCompanion.insert(
          attendanceUuid: Value(attUuid),
          studentUuid: studentUuid,
          name: name,
          rollNumber: rollNumber,
          college: Value(campusCode),
          hostelCode: Value(hostelCode),
          department: Value(department),
          year: Value(year),
          meal: meal,
          date: date,
          timestamp: now,
          verificationMethod: Value(verificationMethod),
          matchScore: Value(effectiveScore),
          isSynced: const Value(false),
        ),
      );
      if (inserted == 0) {
        return {
          'status': 'duplicate',
          'message': 'Attendance already marked for this meal ($meal).',
        };
      }

      Future<Map<String, dynamic>> uploadNow() async {
        try {
          final res = await ApiService.recordAttendance(
            studentUuid: studentUuid,
            meal: meal,
            date: date,
            attendanceUuid: attUuid,
            verificationMethod: verificationMethod,
            matchScore: effectiveScore,
            deviceId: deviceId ?? 'android_warden_device',
          );

          await _db.markMealLogSynced(studentUuid: studentUuid, date: date, meal: meal);

          return {
            'status': 'synced',
            'message': '$name – $meal marked & synced to server.',
            'data': res,
          };
        } catch (e) {
          final msg = e.toString().toLowerCase();
          if (msg.contains('409') || msg.contains('already marked')) {
            await _db.markMealLogSynced(studentUuid: studentUuid, date: date, meal: meal);
            return {
              'status': 'duplicate',
              'message': 'Attendance already marked for this meal ($meal).',
            };
          }

          debugPrint('Offline/unreachable – meal log queued in SQLite: $attUuid');
          return {
            'status': 'offline_queued',
            'message': '$name – $meal saved in SQLite. Will sync automatically when online.',
          };
        }
      }

      // 3a. Optimistic SQLite-first path for sub-second warden throughput:
      // return immediately after SQLite commit and upload asynchronously.
      if (optimisticUpload) {
        delegatedToBackground = true;
        unawaited(
          uploadNow().then((outcome) {
            onBackgroundUploadComplete?.call(
              outcome['status']?.toString() ?? 'offline_queued',
              outcome['message']?.toString() ?? '',
            );
          }).whenComplete(() {
            _inFlightMealKeys.remove(mealKey);
          }),
        );
        return {
          'status': 'optimistic_queued',
          'message': '$name – $meal marked locally (syncing to server...).',
        };
      }

      // 3b. Blocking immediate upload path
      return await uploadNow();
    } finally {
      if (!delegatedToBackground) {
        _inFlightMealKeys.remove(mealKey);
      }
    }
  }

  // -----------------------------------------------------------------------
  // FLUSH UNSYNCED SQLITE MEAL LOGS TO CENTRAL BACKEND
  // -----------------------------------------------------------------------
  Future<int> flushOfflineAttendance() async {
    if (_isSyncing) return 0;
    _isSyncing = true;

    try {
      final token = await ApiService.getSavedToken();
      if (token == null || token.isEmpty) {
        _isSyncing = false;
        return 0;
      }
      final unsyncedAll = await _db.getUnsyncedMealLogs();
      final unsynced = unsyncedAll
          .where((r) => !_inFlightMealKeys.contains('${r.studentUuid}_${r.date}_${r.meal}'))
          .toList();
      if (unsynced.isEmpty) {
        _isSyncing = false;
        return 0;
      }

      final items = <Map<String, dynamic>>[];
      for (final row in unsynced) {
        var attId = row.attendanceUuid;
        if (attId == null || attId.isEmpty) {
          attId = const Uuid().v4();
          await _db.ensureAttendanceUuid(row.studentUuid, row.date, row.meal, attId);
        }
        items.add({
          'attendance_uuid': attId,
          'student_uuid': row.studentUuid,
          'meal': row.meal,
          'date': row.date,
          'timestamp': row.timestamp.toUtc().toIso8601String(),
          'verification_method': row.verificationMethod,
          'match_score':
              row.verificationMethod == 'Manual' ? null : row.matchScore,
          'device_id': 'android_warden_device',
        });
      }

      debugPrint('FLUSHING ${items.length} SQLITE MEAL LOGS TO BACKEND...');
      final result = await ApiService.batchSyncAttendance(items);

      final syncedUuids = (result['synced_uuids'] as List?)?.cast<String>() ?? [];
      final duplicates = (result['duplicates'] as List?)?.cast<String>() ?? [];
      final allDone = [...syncedUuids, ...duplicates];

      await _db.markMealLogsSyncedByUuid(allDone);

      debugPrint('SQLITE FLUSH COMPLETE: ${allDone.length} records synced.');
      _isSyncing = false;
      return allDone.length;
    } catch (e) {
      debugPrint('SQLITE FLUSH FAILED: $e');
      _isSyncing = false;
      return 0;
    }
  }

  Future<int> getPendingOfflineCount() async {
    return _db.countUnsyncedMealLogs();
  }
}
