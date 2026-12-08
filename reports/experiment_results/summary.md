# Perbandingan Kandidat Model (Validation)

Kandidat dipilih berdasarkan **macro F1 pada validation**, bukan test.
Tie-break: CV macro F1 lalu jumlah fitur lebih sedikit.

| Skenario | Fitur | Kernel | Param terbaik | CV F1 | Val acc | Val macro F1 | D00 | D10 | D20 | D40 |
|---|---|---|---|---|---|---|---|---|---|---|
| C5_color_glcm_ltp | 152 | rbf | `{"svc__C": "10", "svc__gamma": "scale"}` | 0.8084 | 0.8125 | **0.8206** | 0.764 | 0.902 | 0.819 | 0.797 |
| C5_color_glcm_ltp | 152 | linear | `{"svc__C": "1"}` | 0.7855 | 0.7900 | **0.7978** | 0.736 | 0.884 | 0.806 | 0.766 |
| C3_ltp | 118 | rbf | `{"svc__C": "10", "svc__gamma": "0.01"}` | 0.7733 | 0.7757 | **0.7817** | 0.723 | 0.866 | 0.808 | 0.729 |
| C4_color_glcm | 34 | rbf | `{"svc__C": "10", "svc__gamma": "scale"}` | 0.7658 | 0.7707 | **0.7793** | 0.725 | 0.870 | 0.772 | 0.750 |
| C4_color_glcm | 34 | linear | `{"svc__C": "10"}` | 0.7456 | 0.7468 | **0.7586** | 0.706 | 0.884 | 0.738 | 0.706 |
| C2_glcm | 16 | rbf | `{"svc__C": "10", "svc__gamma": "scale"}` | 0.7387 | 0.7433 | **0.7521** | 0.711 | 0.867 | 0.752 | 0.678 |
| C3_ltp | 118 | linear | `{"svc__C": "10"}` | 0.7075 | 0.7158 | **0.7244** | 0.648 | 0.833 | 0.758 | 0.658 |
| C2_glcm | 16 | linear | `{"svc__C": "10"}` | 0.6954 | 0.6977 | **0.7074** | 0.672 | 0.851 | 0.704 | 0.603 |
| C1_color | 18 | rbf | `{"svc__C": "10", "svc__gamma": "scale"}` | 0.5383 | 0.5345 | **0.5292** | 0.370 | 0.548 | 0.603 | 0.595 |
| C1_color | 18 | linear | `{"svc__C": "10"}` | 0.4486 | 0.4480 | **0.4241** | 0.234 | 0.415 | 0.578 | 0.469 |

**Kandidat terpilih:** `C5_color_glcm_ltp` + kernel `rbf` (validation macro F1 **0.8206**, CV 0.8084).
