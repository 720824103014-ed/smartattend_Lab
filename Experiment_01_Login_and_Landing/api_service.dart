import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter_secure_storage/flutter_secure_storage.dart';
import 'package:http/http.dart' as http;
import 'package:path_provider/path_provider.dart';

class ApiService {
  // Override at build/run time with --dart-define=HOSTEL_API_URL=http://HOST-PC-IP:8000.
  // A physical Android phone can use http://127.0.0.1:8000 via adb reverse, or PC Wi-Fi IP http://172.20.10.2:8000.
  // Android emulator users can set HOSTEL_API_URL=http://10.0.2.2:8000.
  static const String _configuredBaseUrl = String.fromEnvironment(
    'HOSTEL_API_URL',
    defaultValue: '',
  );
  static const String pcWifiIp = '10.63.134.21';
  static String? _overrideBaseUrl;
  static const String _customBaseUrlKey = 'custom_base_url';

  static Future<void> initBaseUrl() async {
    try {
      final saved = await _storage.read(key: _customBaseUrlKey);
      if (saved != null && saved.trim().isNotEmpty) {
        _overrideBaseUrl = saved.trim().replaceFirst(RegExp(r'/$'), '');
      }
    } catch (e) {
      debugPrint('Error reading custom base url: $e');
    }
  }

  static Future<void> setCustomBaseUrl(String url) async {
    final clean = url.trim().replaceFirst(RegExp(r'/$'), '');
    _overrideBaseUrl = clean;
    await _storage.write(key: _customBaseUrlKey, value: clean);
  }

  static Future<void> resetCustomBaseUrl() async {
    _overrideBaseUrl = null;
    await _storage.delete(key: _customBaseUrlKey);
  }

  static String get baseUrl {
    if (_overrideBaseUrl != null && _overrideBaseUrl!.isNotEmpty) {
      return _overrideBaseUrl!;
    }
    if (_configuredBaseUrl.trim().isNotEmpty) {
      return _configuredBaseUrl.trim().replaceFirst(RegExp(r'/$'), '');
    }
    if (kIsWeb) return 'http://127.0.0.1:8000';
    if (Platform.isAndroid) return 'http://$pcWifiIp:8000';
    return 'http://127.0.0.1:8000';
  }

  static Future<bool> testConnection([String? targetUrl]) async {
    try {
      final target = (targetUrl != null && targetUrl.trim().isNotEmpty)
          ? targetUrl.trim().replaceFirst(RegExp(r'/$'), '')
          : baseUrl;
      final response = await http
          .get(Uri.parse('$target/health'))
          .timeout(_timeout);
      return response.statusCode == 200;
    } catch (_) {
      return false;
    }
  }

  static const FlutterSecureStorage _storage = FlutterSecureStorage();
  static const String _tokenKey = 'access_token';
  static const String _userRoleKey = 'user_role';
  static const String _usernameKey = 'user_username';
  static const String _hostelIdKey = 'user_hostel_id';
  static const Duration _timeout = Duration(seconds: 100);

  static const Set<String> validMeals = {
    'Breakfast',
    'Lunch',
    'Snacks',
    'Dinner',
  };

  // --------------------------------------------------
  // AUTHENTICATION
  // --------------------------------------------------

  static Future<Map<String, dynamic>> login({
    required String username,
    required String password,
  }) async {
    try {
      final response = await http
          .post(
            Uri.parse('$baseUrl/auth/login'),
            headers: {
              'Content-Type': 'application/x-www-form-urlencoded',
              'Accept': 'application/json',
            },
            body: {'username': username, 'password': password},
          )
          .timeout(_timeout);

      if (response.statusCode != 200) {
        throw Exception(_errorMessage(response, 'Login failed. Check your credentials.'));
      }

      final data = _decodeMap(response);
      final token = data['access_token'] as String?;
      if (token == null || token.isEmpty) {
        throw Exception('The server did not return an access token.');
      }

      await _storage.write(key: _tokenKey, value: token);
      await _storage.write(key: _userRoleKey, value: data['role']?.toString() ?? '');
      await _storage.write(key: _usernameKey, value: data['username']?.toString() ?? '');
      if (data['hostel_id'] != null) {
        await _storage.write(key: _hostelIdKey, value: data['hostel_id'].toString());
      }

      return {
        'username': data['username']?.toString() ?? username,
        'role': data['role']?.toString() ?? '',
        'hostel_id': data['hostel_id'],
      };
    } on TimeoutException {
      throw Exception('Login timed out. Check your network and try again.');
    } on http.ClientException catch (e) {
      throw Exception(
        'Cannot connect to the server ($baseUrl): $e.\nMake sure backend is running and LAN IP is reachable.',
      );
    }
  }

  static Future<Map<String, dynamic>> getCurrentUser() async {
    final response = await _authorizedRequest(
      method: 'GET',
      endpoint: '/auth/me',
    );
    return _decodeMap(response);
  }

  static Future<void> logout() async {
    await _storage.delete(key: _tokenKey);
    await _storage.delete(key: _userRoleKey);
    await _storage.delete(key: _usernameKey);
    await _storage.delete(key: _hostelIdKey);
  }

  static Future<String?> getSavedToken() => _storage.read(key: _tokenKey);
  static Future<String?> getSavedRole() => _storage.read(key: _userRoleKey);
  static Future<String?> getSavedUsername() => _storage.read(key: _usernameKey);
  static Future<String?> getSavedHostelId() => _storage.read(key: _hostelIdKey);

  // --------------------------------------------------
  // CAMPUSES & HOSTELS
  // --------------------------------------------------

  static Future<List<Map<String, dynamic>>> getCampuses() async {
    final response = await http.get(Uri.parse('$baseUrl/campuses')).timeout(_timeout);
    if (response.statusCode != 200) {
      throw Exception(_errorMessage(response, 'Failed to fetch campuses'));
    }
    return _decodeList(response, 'campus list');
  }

  static Future<List<Map<String, dynamic>>> getHostels() async {
    final response = await http.get(Uri.parse('$baseUrl/hostels')).timeout(_timeout);
    if (response.statusCode != 200) {
      throw Exception(_errorMessage(response, 'Failed to fetch hostels'));
    }
    return _decodeList(response, 'hostel list');
  }

  // --------------------------------------------------
  // DASHBOARD SUMMARY
  // --------------------------------------------------

  static Future<Map<String, dynamic>> getDashboardSummary({
    required String role,
  }) async {
    final normalizedRole = role.trim().toLowerCase();
    final String endpoint = (normalizedRole == 'admin') ? '/admin/summary' : '/warden/summary';
    final response = await _authorizedRequest(
      method: 'GET',
      endpoint: endpoint,
    );
    return _decodeMap(response);
  }

  // --------------------------------------------------
  // STUDENT ENROLLMENT & MANAGEMENT (ADMIN)
  // --------------------------------------------------

  static Future<Map<String, dynamic>> createStudent({
    required String studentUuid,
    required String name,
    required String rollNumber,
    required int campusId,
    required int hostelId,
    String? roomNumber,
    String? department,
    String? academicYear,
    int? year,
  }) async {
    final body = <String, dynamic>{
      'student_uuid': studentUuid,
      'name': name.trim(),
      'roll_number': rollNumber.trim(),
      'campus_id': campusId,
      'hostel_id': hostelId,
      if (roomNumber != null && roomNumber.trim().isNotEmpty) 'room_number': roomNumber.trim(),
      if (department != null) 'department': department.trim(),
      if (academicYear != null) 'academic_year': academicYear.trim(),
      if (year != null) 'year': year,
    };

    final response = await _authorizedRequest(
      method: 'POST',
      endpoint: '/admin/students',
      body: body,
    );
    return _decodeMap(response);
  }

  static Future<List<Map<String, dynamic>>> getStudents({
    String? search,
    int? campusId,
    int? hostelId,
    bool? isActive,
    int skip = 0,
    int limit = 1000,
  }) async {
    final queryParams = <String, String>{
      'skip': skip.toString(),
      'limit': limit.toString(),
    };
    if (search != null && search.isNotEmpty) queryParams['search'] = search;
    if (campusId != null) queryParams['campus_id'] = campusId.toString();
    if (hostelId != null) queryParams['hostel_id'] = hostelId.toString();
    if (isActive != null) queryParams['is_active'] = isActive.toString();

    final uri = Uri.parse('$baseUrl/admin/students').replace(
      queryParameters: queryParams,
    );
    final response = await _authorizedRequest(method: 'GET', uri: uri);
    return _decodeList(response, 'students list');
  }

  /// Fetches all matching students across pages so 5,000+ rosters never
  /// truncate at the backend's single-request page limit.
  static Future<List<Map<String, dynamic>>> getAllStudentsPaged({
    String? search,
    int? campusId,
    int? hostelId,
    bool? isActive,
    int pageSize = 500,
  }) async {
    final all = <Map<String, dynamic>>[];
    int skip = 0;
    while (true) {
      final page = await getStudents(
        search: search,
        campusId: campusId,
        hostelId: hostelId,
        isActive: isActive,
        skip: skip,
        limit: pageSize,
      );
      all.addAll(page);
      if (page.length < pageSize) break;
      skip += page.length;
    }
    return all;
  }

  static Future<Map<String, dynamic>> updateStudent({
    required String studentUuid,
    String? name,
    String? rollNumber,
    int? campusId,
    int? hostelId,
    String? roomNumber,
    String? department,
    String? academicYear,
    int? year,
    bool? isActive,
  }) async {
    final body = <String, dynamic>{
      if (name != null) 'name': name.trim(),
      if (rollNumber != null) 'roll_number': rollNumber.trim(),
      if (campusId != null) 'campus_id': campusId,
      if (hostelId != null) 'hostel_id': hostelId,
      if (roomNumber != null) 'room_number': roomNumber.trim(),
      if (department != null) 'department': department.trim(),
      if (academicYear != null) 'academic_year': academicYear.trim(),
      if (year != null) 'year': year,
      if (isActive != null) 'is_active': isActive,
    };

    final response = await _authorizedRequest(
      method: 'PUT',
      endpoint: '/admin/students/$studentUuid',
      body: body,
    );
    return _decodeMap(response);
  }

  static Future<Map<String, dynamic>> toggleStudentStatus({
    required String studentUuid,
    required bool isActive,
  }) async {
    final response = await _authorizedRequest(
      method: 'PATCH',
      endpoint: '/admin/students/$studentUuid/status?is_active=$isActive',
    );
    return _decodeMap(response);
  }

  static Future<Map<String, dynamic>> deleteStudent(String studentUuid) async {
    final response = await _authorizedRequest(
      method: 'DELETE',
      endpoint: '/admin/students/$studentUuid',
    );
    return _decodeMap(response);
  }

  static Future<Map<String, dynamic>> importStudentsExcel(String filePath) async {
    final token = await _storage.read(key: _tokenKey);
    if (token == null || token.isEmpty) {
      throw Exception('Please log in first.');
    }

    final uri = Uri.parse('$baseUrl/admin/students/import-excel');
    final request = http.MultipartRequest('POST', uri)
      ..headers['Authorization'] = 'Bearer $token'
      ..files.add(await http.MultipartFile.fromPath('file', filePath));

    final streamed = await request.send().timeout(const Duration(seconds: 120));
    final response = await http.Response.fromStream(streamed);

    if (response.statusCode < 200 || response.statusCode >= 300) {
      throw Exception(_errorMessage(response, 'Excel import failed (${response.statusCode})'));
    }
    return _decodeMap(response);
  }

  // --------------------------------------------------
  // FACE BIOMETRIC TEMPLATES
  // --------------------------------------------------

  static Future<Map<String, dynamic>> saveFaceTemplate({
    required String studentUuid,
    required List<double> embedding,
    String modelName = 'MobileFaceNet',
    String modelVersion = '1.0',
    int templateIndex = 0,
  }) async {
    final body = {
      'embedding': embedding,
      'model_name': modelName,
      'model_version': modelVersion,
      'template_index': templateIndex,
    };

    final response = await _authorizedRequest(
      method: 'POST',
      endpoint: '/admin/students/$studentUuid/face-template',
      body: body,
    );
    return _decodeMap(response);
  }

  static Future<List<Map<String, dynamic>>> saveFaceTemplatesBatch({
    required String studentUuid,
    required List<List<double>> templates,
    String modelName = 'ArcFace-MobileFaceNet',
    String modelVersion = 'ArcFace-MobileFaceNet-v1',
  }) async {
    final body = {
      'templates': templates,
      'model_name': modelName,
      'model_version': modelVersion,
    };

    final response = await _authorizedRequest(
      method: 'POST',
      endpoint: '/admin/students/$studentUuid/face-templates',
      body: body,
    );
    return _decodeList(response, 'save face templates batch');
  }

  static Future<Map<String, dynamic>> getStudentsNeedingReenrollment() async {
    final response = await _authorizedRequest(
      method: 'GET',
      endpoint: '/admin/students/reenrollment-needed',
    );
    return _decodeMap(response);
  }

  static Future<Map<String, dynamic>> checkFaceDuplicate({
    required List<List<double>> templates,
    String? excludeStudentUuid,
    double threshold = 0.56,
  }) async {
    final response = await _authorizedRequest(
      method: 'POST',
      endpoint: '/admin/students/check-face-duplicate',
      body: {
        'templates': templates,
        if (excludeStudentUuid != null)
          'exclude_student_uuid': excludeStudentUuid,
        'threshold': threshold,
      },
    );
    return _decodeMap(response);
  }

  static Future<Map<String, dynamic>> getBiometricConfig() async {
    final response = await _authorizedRequest(
      method: 'GET',
      endpoint: '/config/biometrics',
    );
    return _decodeMap(response);
  }

  static Future<Map<String, dynamic>> updateBiometricConfig(
    Map<String, dynamic> payload,
  ) async {
    final response = await _authorizedRequest(
      method: 'PUT',
      endpoint: '/admin/config/biometrics',
      body: payload,
    );
    return _decodeMap(response);
  }

  // --------------------------------------------------
  // SYNCHRONIZATION (DELTA SYNC FOR WARDEN)
  // --------------------------------------------------

  static Future<Map<String, dynamic>> syncBundle({
    DateTime? since,
    int offset = 0,
    int? limit,
    bool compact = false,
  }) async {
    final queryParams = <String, String>{};
    if (since != null) {
      queryParams['since'] = since.toUtc().toIso8601String();
    }
    if (limit != null) {
      queryParams['offset'] = offset.toString();
      queryParams['limit'] = limit.toString();
    }
    if (compact) {
      queryParams['compact'] = 'true';
    }
    final uri = Uri.parse('$baseUrl/sync/bundle').replace(
      queryParameters: queryParams.isEmpty ? null : queryParams,
    );
    final response = await _authorizedRequest(method: 'GET', uri: uri);
    return _decodeMap(response);
  }

  static Future<List<Map<String, dynamic>>> syncStudents({DateTime? since}) async {
    final queryParams = <String, String>{};
    if (since != null) {
      queryParams['since'] = since.toUtc().toIso8601String();
    }
    final uri = Uri.parse('$baseUrl/sync/students').replace(
      queryParameters: queryParams.isEmpty ? null : queryParams,
    );
    final response = await _authorizedRequest(method: 'GET', uri: uri);
    return _decodeList(response, 'sync student list');
  }

  static Future<List<Map<String, dynamic>>> syncFaceTemplates({DateTime? since}) async {
    final queryParams = <String, String>{};
    if (since != null) {
      queryParams['since'] = since.toUtc().toIso8601String();
    }
    final uri = Uri.parse('$baseUrl/sync/face-templates').replace(
      queryParameters: queryParams.isEmpty ? null : queryParams,
    );
    final response = await _authorizedRequest(method: 'GET', uri: uri);
    return _decodeList(response, 'sync face templates');
  }

  static Future<Map<String, dynamic>> batchSyncAttendance(
    List<Map<String, dynamic>> records,
  ) async {
    final response = await _authorizedRequest(
      method: 'POST',
      endpoint: '/sync/attendance',
      body: {'records': records},
    );
    return _decodeMap(response);
  }

  // --------------------------------------------------
  // ATTENDANCE RECORDING
  // --------------------------------------------------

  static Future<Map<String, dynamic>> recordAttendance({
    required String studentUuid,
    required String meal,
    required String date,
    String? attendanceUuid,
    String verificationMethod = 'Face Recognition',
    double? matchScore,
    String? deviceId,
  }) async {
    final effectiveScore =
        verificationMethod == 'Manual' ? null : matchScore;
    final body = <String, dynamic>{
      'student_uuid': studentUuid,
      'meal': meal,
      'date': date,
      if (attendanceUuid != null) 'attendance_uuid': attendanceUuid,
      'verification_method': verificationMethod,
      if (effectiveScore != null) 'match_score': effectiveScore,
      if (deviceId != null) 'device_id': deviceId,
    };

    final response = await _authorizedRequest(
      method: 'POST',
      endpoint: '/attendance',
      body: body,
    );
    return _decodeMap(response);
  }

  static Future<List<Map<String, dynamic>>> getAttendance({
    String? attendanceDate,
    String? meal,
    int? campusId,
    int? hostelId,
  }) async {
    final queryParameters = <String, String>{};
    if (attendanceDate != null && attendanceDate.isNotEmpty) {
      queryParameters['attendance_date'] = attendanceDate;
    }
    if (meal != null && meal.isNotEmpty) {
      queryParameters['meal'] = meal;
    }
    if (campusId != null) queryParameters['campus_id'] = campusId.toString();
    if (hostelId != null) queryParameters['hostel_id'] = hostelId.toString();

    final uri = Uri.parse('$baseUrl/attendance').replace(
      queryParameters: queryParameters.isEmpty ? null : queryParameters,
    );
    final response = await _authorizedRequest(method: 'GET', uri: uri);
    return _decodeList(response, 'attendance list');
  }

  // --------------------------------------------------
  // ANALYTICS & REPORTS
  // --------------------------------------------------

  static Future<Map<String, dynamic>> getDailyReport(DateTime date) async {
    final day = '${date.year}-${date.month.toString().padLeft(2, '0')}-${date.day.toString().padLeft(2, '0')}';
    final response = await _authorizedRequest(
      method: 'GET',
      endpoint: '/admin/reports/daily?report_date=$day',
    );
    return _decodeMap(response);
  }

  static Future<Map<String, dynamic>> getWeeklyReport({DateTime? endDate}) async {
    final query = endDate != null ? '?end_date=${endDate.year}-${endDate.month.toString().padLeft(2, '0')}-${endDate.day.toString().padLeft(2, '0')}' : '';
    final response = await _authorizedRequest(
      method: 'GET',
      endpoint: '/admin/reports/weekly$query',
    );
    return _decodeMap(response);
  }

  static Future<Map<String, dynamic>> getMonthlyReport(int year, int month) async {
    final response = await _authorizedRequest(
      method: 'GET',
      endpoint: '/admin/reports/monthly?year=$year&month=$month',
    );
    return _decodeMap(response);
  }

  static Future<Map<String, dynamic>> getYearlyReport(int year) async {
    final response = await _authorizedRequest(
      method: 'GET',
      endpoint: '/admin/reports/monthly?year=$year&month=12',
    );
    return _decodeMap(response);
  }

  static Future<Map<String, dynamic>> getCampusAnalytics() async {
    final response = await _authorizedRequest(
      method: 'GET',
      endpoint: '/admin/reports/campus',
    );
    return _decodeMap(response);
  }

  static Future<Map<String, dynamic>> getHostelAnalytics() async {
    final response = await _authorizedRequest(
      method: 'GET',
      endpoint: '/admin/reports/hostel',
    );
    return _decodeMap(response);
  }

  // --------------------------------------------------
  // EXCEL REPORT DOWNLOADS
  // --------------------------------------------------

  static Future<String> downloadExcelReport({
    required String endpoint,
    required String defaultFilename,
  }) async {
    final token = await _storage.read(key: _tokenKey);
    final uri = Uri.parse('$baseUrl$endpoint');

    final response = await http.get(
      uri,
      headers: {
        if (token != null) 'Authorization': 'Bearer $token',
      },
    ).timeout(const Duration(seconds: 120));

    if (response.statusCode != 200) {
      throw Exception('Failed to download report (HTTP ${response.statusCode})');
    }

    final bytes = response.bodyBytes;
    Directory? dir;

    if (Platform.isWindows) {
      dir = await getDownloadsDirectory() ?? await getApplicationDocumentsDirectory();
    } else {
      dir = await getApplicationDocumentsDirectory();
    }

    final savePath = '${dir.path}${Platform.pathSeparator}$defaultFilename';
    final file = File(savePath);
    await file.writeAsBytes(bytes);
    return savePath;
  }

  // --------------------------------------------------
  // WARDEN & DEVICE MANAGEMENT
  // --------------------------------------------------

  static Future<List<Map<String, dynamic>>> listWardens() async {
    final response = await _authorizedRequest(method: 'GET', endpoint: '/admin/wardens');
    return _decodeList(response, 'wardens list');
  }

  static Future<List<Map<String, dynamic>>> listDevices() async {
    final response = await _authorizedRequest(method: 'GET', endpoint: '/admin/devices');
    return _decodeList(response, 'devices list');
  }

  static Future<Map<String, dynamic>> createWarden({
    required String username,
    required String password,
    required int hostelId,
  }) async {
    final response = await _authorizedRequest(
      method: 'POST',
      endpoint: '/admin/wardens',
      body: {
        'username': username,
        'password': password,
        'hostel_id': hostelId,
      },
    );
    return _decodeMap(response);
  }

  static Future<List<Map<String, dynamic>>> listAuditLogs() async {
    final response = await _authorizedRequest(method: 'GET', endpoint: '/admin/audit-logs');
    return _decodeList(response, 'audit logs');
  }

  // --------------------------------------------------
  // COMMON HTTP HELPER
  // --------------------------------------------------

  static Future<http.Response> _authorizedRequest({
    required String method,
    String? endpoint,
    Uri? uri,
    Map<String, dynamic>? body,
  }) async {
    final token = await _storage.read(key: _tokenKey);
    if (token == null || token.isEmpty) {
      throw Exception('Please log in first.');
    }

    final requestUri = uri ?? Uri.parse('$baseUrl$endpoint');
    final headers = <String, String>{
      'Accept': 'application/json',
      'Authorization': 'Bearer $token',
      if (method == 'POST' || method == 'PUT' || method == 'PATCH')
        'Content-Type': 'application/json',
    };

    try {
      late final http.Response response;
      final encodedBody = body != null ? jsonEncode(body) : null;

      switch (method) {
        case 'GET':
          response = await http.get(requestUri, headers: headers).timeout(_timeout);
          break;
        case 'POST':
          response = await http.post(requestUri, headers: headers, body: encodedBody).timeout(_timeout);
          break;
        case 'PUT':
          response = await http.put(requestUri, headers: headers, body: encodedBody).timeout(_timeout);
          break;
        case 'PATCH':
          response = await http.patch(requestUri, headers: headers, body: encodedBody).timeout(_timeout);
          break;
        case 'DELETE':
          response = await http.delete(requestUri, headers: headers, body: encodedBody).timeout(_timeout);
          break;
        default:
          throw ArgumentError('Unsupported HTTP method: $method');
      }

      if (response.statusCode == 401) {
        await logout();
        throw Exception('Your session expired. Please log in again.');
      }

      if (response.statusCode == 403) {
        throw Exception(_errorMessage(response, 'You do not have permission to perform this operation.'));
      }

      if (response.statusCode < 200 || response.statusCode >= 300) {
        throw Exception(_errorMessage(response, 'Request failed.'));
      }

      return response;
    } on TimeoutException {
      throw Exception(
        'The server took too long to respond (Render free tier may still be waking up). Try again.',
      );
    } on http.ClientException catch (e) {
      throw Exception('Cannot connect to the server ($baseUrl): $e');
    }
  }

  static Map<String, dynamic> _decodeMap(http.Response response) {
    try {
      final dynamic decoded = jsonDecode(response.body);
      if (decoded is! Map) throw Exception('Server returned an invalid object.');
      return Map<String, dynamic>.from(decoded);
    } on FormatException {
      throw Exception('Server returned invalid JSON.');
    }
  }

  static List<Map<String, dynamic>> _decodeList(http.Response response, String desc) {
    try {
      final dynamic decoded = jsonDecode(response.body);
      if (decoded is! List) throw Exception('Server returned invalid $desc.');
      return decoded.map((i) => Map<String, dynamic>.from(i as Map)).toList();
    } on FormatException {
      throw Exception('Server returned invalid JSON.');
    }
  }

  static String _errorMessage(http.Response response, String fallback) {
    try {
      final decoded = jsonDecode(response.body);
      if (decoded is Map && decoded['detail'] != null) {
        return '${decoded['detail']} (HTTP ${response.statusCode})';
      }
    } catch (_) {}
    return '$fallback (HTTP ${response.statusCode})';
  }
}
