# Issue #30 — Gerçek RDD2022 Dashcam Doğrulama Kümesinde YOLOv8s / YOLOv8m vs. Heuristic Kıyaslaması

| model | dataset | gt_boxes | map50 | ap_D00 | ap_D10 | ap_D20 | ap_D40 | precision | recall | f1 | img_damage_acc | rdi_mae | rdi_pearson_r | cpu_ms_kare | cpu_fps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HeuristicRoadDetector (Doku/Kontrast Baz) | RDD2022 val (JP+CZ+IN, n=60) | 123 | 0.0099 | 0.0099 | 0.0099 | 0.0099 | 0.0099 | 0.0 | 0.0 | 0.0 | 0.8333 | 0.382 | -0.2432 | 71.0 | 14.1 |
| YOLOv8s (dronefreak/rdd2022-yolov8s) | RDD2022 val (JP+CZ+IN, n=60) | 123 | 0.2563 | 0.38 | 0.0743 | 0.5612 | 0.0099 | 0.5152 | 0.2764 | 0.3598 | 0.6667 | 0.2668 | 0.2781 | 163.0 | 6.1 |
| YOLOv8m (dronefreak/rdd2022-yolov8m) | RDD2022 val (JP+CZ+IN, n=60) | 123 | 0.2496 | 0.3608 | 0.1412 | 0.4866 | 0.0099 | 0.5161 | 0.2602 | 0.3459 | 0.6833 | 0.272 | 0.3084 | 380.3 | 2.6 |
| YOLOv8s-RDD (oracl4/RoadDamageDetection) | RDD2022 val (JP+CZ+IN, n=60) | 123 | 0.508 | 0.3649 | 0.3416 | 0.7629 | 0.5626 | 0.7529 | 0.5203 | 0.6154 | 0.7833 | 0.2077 | 0.7585 | 155.7 | 6.4 |
