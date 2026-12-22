import 'package:flutter/material.dart';

import '../services/sync_service.dart';

/// Opens a live threshold adjustment dialog for wardens.
/// Changes persist locally on the device via [SyncService.setWardenThresholdOverride]
/// without modifying enrolled student templates or requiring re-enrolment.
Future<bool> showWardenThresholdDialog(BuildContext context) async {
  final sync = SyncService.instance;
  final serverDefault = sync.serverMatchConfig.verifiedThreshold;
  double selected = sync.matchConfig.verifiedThreshold.clamp(0.55, 0.92);

  final applied = await showDialog<bool>(
    context: context,
    builder: (ctx) => StatefulBuilder(
      builder: (ctx, setDialogState) {
        final singleVal = (selected + 0.04).clamp(selected, 0.95);
        return AlertDialog(
          title: const Row(
            children: [
              Icon(Icons.tune, color: Color(0xFF0F766E)),
              SizedBox(width: 8),
              Expanded(child: Text('Adjust Match Threshold')),
            ],
          ),
          content: SingleChildScrollView(
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                Text(
                  'Lower threshold helps in dim/night lighting; higher threshold is stricter against wrong matches.',
                  style: TextStyle(fontSize: 12, color: Colors.grey.shade700),
                ),
                const SizedBox(height: 14),
                Center(
                  child: Text(
                    '${selected.toStringAsFixed(2)}  (${(selected * 100).round()}%)',
                    style: const TextStyle(
                      fontSize: 22,
                      fontWeight: FontWeight.bold,
                      color: Color(0xFF0F766E),
                    ),
                  ),
                ),
                Center(
                  child: Text(
                    'Single-student floor: ${singleVal.toStringAsFixed(2)} • Server default: ${serverDefault.toStringAsFixed(2)}',
                    style: TextStyle(fontSize: 11, color: Colors.grey.shade600),
                  ),
                ),
                Slider(
                  value: selected,
                  min: 0.55,
                  max: 0.92,
                  divisions: 37,
                  activeColor: const Color(0xFF0F766E),
                  label: selected.toStringAsFixed(2),
                  onChanged: (v) {
                    setDialogState(
                      () => selected = (v * 100).roundToDouble() / 100.0,
                    );
                  },
                ),
                const SizedBox(height: 6),
                Wrap(
                  spacing: 8,
                  runSpacing: 6,
                  alignment: WrapAlignment.center,
                  children: [
                    ActionChip(
                      label: const Text('Night (0.68)'),
                      onPressed: () => setDialogState(() => selected = 0.68),
                    ),
                    ActionChip(
                      label: const Text('Balanced (0.75)'),
                      onPressed: () => setDialogState(() => selected = 0.75),
                    ),
                    ActionChip(
                      label: const Text('Strict (0.83)'),
                      onPressed: () => setDialogState(() => selected = 0.83),
                    ),
                  ],
                ),
              ],
            ),
          ),
          actions: [
            TextButton(
              onPressed: () async {
                await sync.setWardenThresholdOverride(null);
                if (ctx.mounted) Navigator.of(ctx).pop(true);
              },
              child: const Text('Reset Default'),
            ),
            TextButton(
              onPressed: () => Navigator.of(ctx).pop(false),
              child: const Text('Cancel'),
            ),
            ElevatedButton(
              style: ElevatedButton.styleFrom(
                backgroundColor: const Color(0xFF0F766E),
                foregroundColor: Colors.white,
              ),
              onPressed: () async {
                await sync.setWardenThresholdOverride(selected);
                if (ctx.mounted) Navigator.of(ctx).pop(true);
              },
              child: const Text('Apply'),
            ),
          ],
        );
      },
    ),
  );
  return applied == true;
}
