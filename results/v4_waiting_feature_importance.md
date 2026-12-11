# Issue #32 — Bekleme Kestirimi Permütasyon Özellik Önemi

| model | feature | label | mae_increase_min | std_min |
| --- | --- | --- | --- | --- |
| PyTorch LSTM (4-Saat Pencere) | sockets | İstasyon Soket Kapasitesi | 0.9688 | 0.1304 |
| PyTorch LSTM (4-Saat Pencere) | hour | Günün Saati (Fourier + Gecikme) | 0.3638 | 0.0535 |
| PyTorch LSTM (4-Saat Pencere) | is_weekend | Hafta İçi / Hafta Sonu | 0.012 | 0.0406 |
| PyTorch LSTM (4-Saat Pencere) | power_kw | İstasyon Gücü (kW) | 0.0 | 0.0 |
| PyTorch LSTM (4-Saat Pencere) | dc | DC / AC Türü | 0.0 | 0.0 |
