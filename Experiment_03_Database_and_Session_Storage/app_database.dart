import 'package:drift/drift.dart';
import 'package:drift_flutter/drift_flutter.dart';

part 'app_database.g.dart';

@DataClassName('Student')
class Students extends Table {
  IntColumn get id => integer().autoIncrement()();

  TextColumn get studentUuid => text().unique()();

  TextColumn get name => text()();

  TextColumn get rollNumber => text().unique()();

  TextColumn get college => text().nullable()();

  TextColumn get hostelCode => text().nullable()();

  IntColumn get hostelId => integer().nullable()();

  TextColumn get roomNumber => text().nullable()();

  TextColumn get department => text().nullable()();

  TextColumn get academicYear => text().nullable()();

  IntColumn get year => integer().nullable()();

  // Stores only the 192-d MobileFaceNet embedding numbers (JSON float array)
  TextColumn get embedding => text().nullable()();

  BoolColumn get isActive => boolean().withDefault(const Constant(true))();

  DateTimeColumn get updatedAt => dateTime().withDefault(currentDateAndTime)();

  DateTimeColumn get createdAt => dateTime().withDefault(currentDateAndTime)();
}

@DataClassName('MealLog')
class MealLogs extends Table {
  TextColumn get attendanceUuid => text().nullable()();

  TextColumn get studentUuid => text()();

  TextColumn get name => text()();

  TextColumn get rollNumber => text()();

  TextColumn get college => text().nullable()();

  TextColumn get hostelCode => text().nullable()();

  TextColumn get department => text().nullable()();

  IntColumn get year => integer().nullable()();

  // Breakfast, Lunch, Snacks, Dinner
  TextColumn get meal => text()();

  // YYYY-MM-DD
  TextColumn get date => text()();

  DateTimeColumn get timestamp => dateTime()();

  TextColumn get verificationMethod =>
      text().withDefault(const Constant('Face Recognition'))();

  RealColumn get matchScore => real().nullable()();

  BoolColumn get isSynced => boolean().withDefault(const Constant(false))();

  // Prevent the same student from receiving the same meal
  // more than once on the same date.
  @override
  Set<Column<Object>> get primaryKey => {studentUuid, date, meal};
}

@DriftDatabase(tables: [Students, MealLogs])
class AppDatabase extends _$AppDatabase {
  AppDatabase([QueryExecutor? executor]) : super(executor ?? _openConnection());

  @override
  int get schemaVersion => 3;

  @override
  MigrationStrategy get migration => MigrationStrategy(
    onUpgrade: (migrator, from, to) async {
      if (from < 2) {
        await migrator.createTable(mealLogs);
      }
      if (from < 3) {
        await customStatement(
          'ALTER TABLE students ADD COLUMN hostel_code TEXT;',
        ).catchError((_) {});
        await customStatement(
          'ALTER TABLE students ADD COLUMN hostel_id INTEGER;',
        ).catchError((_) {});
        await customStatement(
          'ALTER TABLE students ADD COLUMN room_number TEXT;',
        ).catchError((_) {});
        await customStatement(
          'ALTER TABLE students ADD COLUMN academic_year TEXT;',
        ).catchError((_) {});
        await customStatement(
          'ALTER TABLE students ADD COLUMN is_active INTEGER NOT NULL DEFAULT 1;',
        ).catchError((_) {});
        await customStatement(
          'ALTER TABLE students ADD COLUMN updated_at INTEGER NOT NULL DEFAULT 0;',
        ).catchError((_) {});
        await customStatement(
          'ALTER TABLE meal_logs ADD COLUMN attendance_uuid TEXT;',
        ).catchError((_) {});
        await customStatement(
          'ALTER TABLE meal_logs ADD COLUMN hostel_code TEXT;',
        ).catchError((_) {});
        await customStatement(
          'ALTER TABLE meal_logs ADD COLUMN is_synced INTEGER NOT NULL DEFAULT 0;',
        ).catchError((_) {});
      }
    },
  );

  Future<void> upsertStudentsBatch(List<StudentsCompanion> entries) async {
    if (entries.isEmpty) return;
    await transaction(() async {
      final existingRows = await select(students).get();
      final existingIdByUuid = <String, int>{
        for (final row in existingRows) row.studentUuid: row.id,
      };
      final resolved = <StudentsCompanion>[];
      for (final entry in entries) {
        final existingId = existingIdByUuid[entry.studentUuid.value];
        if (existingId != null) {
          resolved.add(entry.copyWith(id: Value(existingId)));
        } else {
          resolved.add(entry);
        }
      }
      await batch((b) {
        b.insertAllOnConflictUpdate(students, resolved);
      });
    });
  }

  Future<void> updateStudentEmbedding(
    String studentUuid,
    String embeddingJson,
  ) async {
    await (update(students)
          ..where((t) => t.studentUuid.equals(studentUuid)))
        .write(
          StudentsCompanion(
            embedding: Value(embeddingJson),
            updatedAt: Value(DateTime.now().toUtc()),
          ),
        );
  }

  Future<void> replaceAllStudents(List<StudentsCompanion> entries) async {
    await transaction(() async {
      await delete(students).go();
      if (entries.isNotEmpty) {
        await batch((b) {
          b.insertAll(students, entries, mode: InsertMode.insertOrReplace);
        });
      }
    });
  }

  Future<int> insertStudent(StudentsCompanion student) {
    return into(students).insertOnConflictUpdate(student);
  }

  Future<List<Student>> getAllStudents() {
    return (select(students)..orderBy([(t) => OrderingTerm.asc(t.name)])).get();
  }

  Future<Student?> getStudentByRollNumber(String rollNumber) {
    return (select(
      students,
    )..where((table) => table.rollNumber.equals(rollNumber))).getSingleOrNull();
  }

  Future<int> insertMealLog(MealLogsCompanion mealLog) {
    return transaction(() async {
      final existing = await findMealLog(
        studentUuid: mealLog.studentUuid.value,
        date: mealLog.date.value,
        meal: mealLog.meal.value,
      );
      if (existing != null) return 0;
      await into(mealLogs).insert(mealLog, mode: InsertMode.insertOrIgnore);
      return 1;
    });
  }

  Future<void> upsertSyncedMealLogs(List<MealLogsCompanion> entries) async {
    if (entries.isEmpty) return;
    await transaction(() async {
      await batch((b) {
        b.insertAll(mealLogs, entries, mode: InsertMode.insertOrIgnore);
        for (final e in entries) {
          b.update(
            mealLogs,
            const MealLogsCompanion(isSynced: Value(true)),
            where: (t) =>
                t.studentUuid.equals(e.studentUuid.value) &
                t.date.equals(e.date.value) &
                t.meal.equals(e.meal.value) &
                t.isSynced.equals(false),
          );
        }
      });
    });
  }

  Future<List<MealLog>> getAllMealLogs() {
    return (select(mealLogs)..orderBy([
          (table) => OrderingTerm(
            expression: table.timestamp,
            mode: OrderingMode.desc,
          ),
        ]))
        .get();
  }

  Future<List<MealLog>> getUnsyncedMealLogs() {
    return (select(mealLogs)..where((t) => t.isSynced.equals(false))).get();
  }

  Future<int> countUnsyncedMealLogs() async {
    final rows = await getUnsyncedMealLogs();
    return rows.length;
  }

  Future<void> markMealLogSynced({
    required String studentUuid,
    required String date,
    required String meal,
  }) async {
    await (update(mealLogs)..where(
          (t) =>
              t.studentUuid.equals(studentUuid) &
              t.date.equals(date) &
              t.meal.equals(meal),
        ))
        .write(const MealLogsCompanion(isSynced: Value(true)));
  }

  Future<void> markMealLogsSyncedByUuid(List<String> attendanceUuids) async {
    if (attendanceUuids.isEmpty) return;
    await (update(mealLogs)
          ..where((t) => t.attendanceUuid.isIn(attendanceUuids)))
        .write(const MealLogsCompanion(isSynced: Value(true)));
  }

  Future<void> ensureAttendanceUuid(
    String studentUuid,
    String date,
    String meal,
    String attendanceUuid,
  ) async {
    await (update(mealLogs)
          ..where(
            (t) =>
                t.studentUuid.equals(studentUuid) &
                t.date.equals(date) &
                t.meal.equals(meal),
          ))
        .write(MealLogsCompanion(attendanceUuid: Value(attendanceUuid)));
  }

  Future<MealLog?> findMealLog({
    required String studentUuid,
    required String date,
    required String meal,
  }) {
    return (select(mealLogs)..where(
          (table) =>
              table.studentUuid.equals(studentUuid) &
              table.date.equals(date) &
              table.meal.equals(meal),
        ))
        .getSingleOrNull();
  }
}

QueryExecutor _openConnection() {
  return driftDatabase(name: 'hostel_food_database');
}
