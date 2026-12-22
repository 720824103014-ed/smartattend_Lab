import 'package:flutter/foundation.dart';
import 'package:hive_flutter/hive_flutter.dart';

import 'api_service.dart';
import 'room_attendance_api_service.dart';

/// Isolated offline queue for Hostel Room Attendance.
/// Uses its own Hive box ('room_attendance_queue') so Mess queues are untouched.
class RoomSyncService {
  static final RoomSyncService instance = RoomSyncService._internal();
  RoomSyncService._internal();

  static const String _boxName = 'room_attendance_queue';
  bool _isFlushing = false;

  Future<Box> _openBox() async {
    if (Hive.isBoxOpen(_boxName)) {
      return Hive.box(_boxName);
    }
    return Hive.openBox(_boxName);
  }

  Future<int> getPendingCount() async {
    final box = await _openBox();
    return box.length;
  }

  Future<void> enqueueEvent(Map<String, dynamic> event) async {
    final box = await _openBox();
    final key = event['event_uuid']?.toString() ?? DateTime.now().microsecondsSinceEpoch.toString();
    await box.put(key, event);
  }

  Future<Map<String, int>> flushPendingEvents() async {
    if (_isFlushing) return {'synced': 0, 'duplicates': 0, 'errors': 0};
    _isFlushing = true;
    try {
      final token = await ApiService.getSavedToken();
      if (token == null || token.isEmpty) {
        return {'synced': 0, 'duplicates': 0, 'errors': 0};
      }
      final box = await _openBox();
      if (box.isEmpty) return {'synced': 0, 'duplicates': 0, 'errors': 0};

      final keys = box.keys.toList();
      final events = <Map<String, dynamic>>[];
      for (final k in keys) {
        final v = box.get(k);
        if (v is Map) {
          events.add(Map<String, dynamic>.from(v));
        }
      }
      if (events.isEmpty) return {'synced': 0, 'duplicates': 0, 'errors': 0};

      final res = await RoomAttendanceApiService.syncOfflineEvents(events);
      final results = (res['results'] as List?) ?? [];
      for (final r in results) {
        if (r is Map && r['status'] == 'ok' && r['event_uuid'] != null) {
          await box.delete(r['event_uuid'].toString());
        }
      }
      return {
        'synced': (res['synced'] as num?)?.toInt() ?? 0,
        'duplicates': (res['duplicates'] as num?)?.toInt() ?? 0,
        'errors': (res['errors'] as num?)?.toInt() ?? 0,
      };
    } catch (e) {
      debugPrint('RoomSyncService flush error: $e');
      return {'synced': 0, 'duplicates': 0, 'errors': 1};
    } finally {
      _isFlushing = false;
    }
  }
}
