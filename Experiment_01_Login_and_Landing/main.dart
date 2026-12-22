import 'dart:async';
import 'dart:io';

import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:hive_flutter/hive_flutter.dart';
import 'package:permission_handler/permission_handler.dart';

import 'screens/admin_dashboard_screen.dart';
import 'screens/login_screen.dart';
import 'screens/room_warden_dashboard_screen.dart';
import 'screens/warden_verification_screen.dart';
import 'services/api_service.dart';
import 'services/sync_service.dart';

List<CameraDescription> cameras = [];

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();

  // Initialize Hive offline persistence
  await Hive.initFlutter();
  await Hive.openBox('students');
  await Hive.openBox('meal_logs');
  await Hive.openBox('offline_attendance_queue');
  await Hive.openBox('sync_meta');

  // Initialize background offline attendance sync engine
  SyncService.instance.initialize();

  // Camera permissions (Android/iOS only)
  if (!kIsWeb && (Platform.isAndroid || Platform.isIOS)) {
    try {
      final status = await Permission.camera.request();
      if (!status.isGranted) {
        debugPrint('Camera permission denied.');
      }
    } catch (e) {
      debugPrint('Camera permission error: $e');
    }
  }

  // Load available hardware cameras asynchronously so it does not block app startup or window display
  availableCameras().timeout(const Duration(seconds: 2), onTimeout: () => []).then((camList) {
    cameras = camList;
    debugPrint('Hardware cameras initialized: ${cameras.length}');
  }).catchError((e) {
    debugPrint('Hardware camera initialization error: $e');
    cameras = [];
  });

  runApp(const HostelFoodAttendanceApp());
}

class HostelFoodAttendanceApp extends StatefulWidget {
  const HostelFoodAttendanceApp({super.key});

  @override
  State<HostelFoodAttendanceApp> createState() => _HostelFoodAttendanceAppState();
}

class _HostelFoodAttendanceAppState extends State<HostelFoodAttendanceApp> {
  Widget? _initialScreen;

  @override
  void initState() {
    super.initState();
    _determineInitialScreen();
  }

  Future<void> _determineInitialScreen() async {
    final isDesktop = !kIsWeb && (Platform.isWindows || Platform.isLinux || Platform.isMacOS);
    final defaultRole = isDesktop ? 'admin' : 'warden';

    try {
      await ApiService.initBaseUrl();
      final token = await ApiService.getSavedToken();
      if (token != null && token.isNotEmpty) {
        String? role = (await ApiService.getSavedRole())?.toLowerCase();
        try {
          final user = await ApiService.getCurrentUser().timeout(const Duration(seconds: 2));
          role = user['role']?.toString().toLowerCase() ?? role;
        } catch (e) {
          // If unauthorized (expired/invalid token), force login; if offline, use saved role
          if (e.toString().contains('401') || e.toString().contains('403')) {
            await ApiService.logout();
            role = null;
          }
        }

        if (!mounted) return;
        if (role == 'admin') {
          setState(() => _initialScreen = const AdminDashboardScreen());
          return;
        } else if (role == 'room_warden') {
          setState(() => _initialScreen = const RoomWardenDashboardScreen());
          return;
        } else if (role == 'warden') {
          setState(() => _initialScreen = const WardenVerificationScreen());
          return;
        }
      }
    } catch (_) {
      // Token missing or invalid
    }

    if (!mounted) return;
    setState(() => _initialScreen = LoginScreen(role: defaultRole));
  }

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'SmartAttend - Student Attendance Management System',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(
          seedColor: const Color(0xFF1E3A8A),
          primary: const Color(0xFF1E3A8A),
        ),
        useMaterial3: true,
        fontFamily: 'Segoe UI',
      ),
      home: _initialScreen ??
          const Scaffold(
            body: Center(
              child: CircularProgressIndicator(),
            ),
          ),
    );
  }
}
