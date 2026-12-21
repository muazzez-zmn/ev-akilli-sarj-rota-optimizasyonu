# Issue #30 — Gerçek RDD2022 Dashcam Doğrulama Kümesinde YOLOv8s / YOLOv8m vs. Heuristic Kıyaslaması

| model | dataset | gt_boxes | map50 | ap_D00 | ap_D10 | ap_D20 | ap_D40 | precision | recall | f1 | img_damage_acc | rdi_mae | rdi_pearson_r | rdi_r_ci95 | cpu_ms_kare | cpu_fps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HeuristicRoadDetector (Doku/Kontrast Baz) | RDD2022 val (JP+CZ+IN, n=60) | 123 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.8333 | 0.382 | -0.2432 | [-0.452, -0.016] | 54.2 | 18.5 |
| YOLOv8s (dronefreak/rdd2022-yolov8s) | RDD2022 val (JP+CZ+IN, n=60) | 123 | 0.3245 | 0.4813 | 0.2037 | 0.6132 | 0.0 | 0.5294 | 0.3659 | 0.4327 | 0.75 | 0.255 | 0.2964 | [0.064, 0.513] | 165.2 | 6.1 |
| YOLOv8m (dronefreak/rdd2022-yolov8m) | RDD2022 val (JP+CZ+IN, n=60) | 123 | 0.2797 | 0.4235 | 0.1511 | 0.5442 | 0.0 | 0.4524 | 0.3089 | 0.3671 | 0.7167 | 0.2621 | 0.2979 | [0.063, 0.527] | 445.7 | 2.2 |
| YOLOv8s-RDD (oracl4/RoadDamageDetection) | RDD2022 val (JP+CZ+IN, n=60) | 123 | 0.5326 | 0.3832 | 0.3936 | 0.791 | 0.5626 | 0.6733 | 0.5528 | 0.6071 | 0.8333 | 0.1956 | 0.7785 | [0.626, 0.870] | 159.4 | 6.3 |
