# D-FINE-S Person — model detekcji osób

## 1. Opis

Model D-FINE-S Person służy do wykrywania osób na obrazach i klatkach wideo.

W projekcie **PersonTracker** jest wykorzystywany do detekcji osób w obrazie z kamery. Wyniki detekcji są następnie przekazywane do modułu ByteTrack, który odpowiada za śledzenie obiektów pomiędzy kolejnymi klatkami.

Model jest uruchamiany lokalnie za pomocą ONNX Runtime. Nie wymaga środowiska PyTorch podczas działania aplikacji.

## 2. Pochodzenie modelu

Model został pobrany z repozytorium Hugging Face:

- Repozytorium: [obendidi/dfine-s-person-ONNX](https://huggingface.co/obendidi/dfine-s-person-ONNX)
- Plik: `onnx/model.onnx`
- Przypięta rewizja: `e18f398081654877990b7f538eced3e060e49766`
- Bezpośredni adres pobrania:

  `https://huggingface.co/obendidi/dfine-s-person-ONNX/resolve/e18f398081654877990b7f538eced3e060e49766/onnx/model.onnx`

### Model bazowy i dane treningowe

Według deklaracji autora repozytorium:

- model bazowy: `dfine_s_coco.pth`,
- model bazowy wykorzystuje wariant COCO,
- dostrajanie obejmowało dane Open Images, COCO oraz dane syntetyczne,
- autor deklaruje, że nie wykorzystywał zbiorów Objects365, CrowdHuman ani zbiorów benchmarkowych MOT.

Powyższe informacje opisują deklaracje autora opublikowanego modelu. Nie stanowią niezależnego audytu pochodzenia wag.

## 3. Licencja

Repozytorium modelu deklaruje licencję **Apache License 2.0**.

Tekst licencji:  
https://www.apache.org/licenses/LICENSE-2.0

Przed wykorzystaniem modelu w dystrybucji komercyjnej należy zachować dokumentację źródłową i sprawdzić komplet warunków licencyjnych dotyczących konkretnej rewizji modelu oraz jego komponentów.

Sama konwersja modelu do ONNX nie zmienia warunków licencyjnych wynikających z pochodzenia wag.

## 4. Lokalny artefakt

Plik modelu:

```text
model.onnx
```

Rozmiar: około 41,2 MiB (43 207 852 bajty).

### Suma kontrolna

Algorytm: SHA-256

```text
5C12C00ED897C8720F566AD6C7632E65FFB03088CD3C547C5373A9044B3A21C4
```

Sumę można zweryfikować w PowerShell:

```powershell
Get-FileHash model.onnx -Algorithm SHA256
```

Suma kontrolna identyfikuje lokalny artefakt. Nie stanowi samodzielnego potwierdzenia zgodności z plikiem źródłowym.

## 5. Interfejs ONNX

### Wejście

| Parametr | Wartość |
|---|---|
| Nazwa | `pixel_values` |
| Typ | `float32` |
| Kształt | `[1, 3, 640, 960]` |
| Układ | NCHW |
| Kolor | RGB |

### Wyjścia

| Parametr | Opis |
|---|---|
| `logits` | Wyniki klasyfikacji |
| `pred_boxes` | Przewidywane współrzędne ramek ograniczających |

Wyniki klasyfikacji wymagają zastosowania funkcji sigmoid. Współrzędne ramek są zwracane w znormalizowanym formacie `cxcywh` i przekształcane do formatu `xyxy`.

Model nie wykonuje NMS (Non-Maximum Suppression) w zastosowanym pipeline.

## 6. Preprocessing

Obraz wejściowy jest przygotowywany w następujący sposób:

1. Konwersja BGR → RGB.
2. Zmiana rozmiaru obrazu do 960 × 640 pikseli.
3. Konwersja danych do `float32`.
4. Normalizacja wartości pikseli przez podzielenie przez 255.
5. Zmiana układu danych z HWC na CHW.
6. Dodanie wymiaru batch.

## 7. Konfiguracja PersonTracker

Aktualna konfiguracja detektora:

```cpp
PersonTracker::DFineDetector detector(
    "models/candidates/dfine-s-person/model.onnx",
    0.40F
);
```

Próg confidence wynosi `0.40`.

Został wybrany jako robocza wartość domyślna ze względu na priorytet wykrywania możliwie dużej liczby osób (recall).

## 8. Wyniki ewaluacji

### COCO 2017

Wyniki ewaluacji modelu na zbiorze COCO 2017:

| Metryka | Wynik |
|---|---:|
| AP | 0.5818 |
| AP50 | 0.8277 |
| AP75 | 0.6276 |
| AR100 | 0.7154 |

### Ewaluacja progu confidence

Dla progu `0.40`:

| Metryka | IoU = 0.50 | IoU = 0.75 |
|---|---:|---:|
| Precision | 66.25% | 54.56% |
| Recall | 82.89% | 66.81% |
| F1 | 73.64% | 60.07% |

Wartości pochodzą z przeprowadzonej ewaluacji na COCO 2017 przy konfiguracji `maxDets=300`.

### Wydajność

Pomiar inferencji na CPU:

| Metryka | Wynik |
|---|---:|
| Średni czas inferencji | 184.49 ms |
| Mediana | 184.23 ms |
| P95 | 196.68 ms |
| Średnia wydajność | 5.42 FPS |

Są to wyniki benchmarku inferencji, a nie pełnego pipeline aplikacji.

## 9. Weryfikacja integracji

Model został przetestowany w aplikacji PersonTracker.

Zweryfikowano:

- poprawne ładowanie modelu przez ONNX Runtime,
- poprawność wejściowego preprocessingu,
- dekodowanie wyników modelu,
- generowanie ramek ograniczających i wartości confidence,
- działanie przy różnych rozdzielczościach obrazu,
- współpracę z ByteTrack,
- działanie kompletnego pipeline z kamerą.

Aktualny pipeline:

```text
Camera
  |
  v
DFineDetector
  |
  v
ByteTracker
  |
  v
DetectionView
  |
  v
Display
```

Testy projektu: 157/157 zakończonych powodzeniem w momencie dokumentowania integracji.

## 10. Struktura katalogu

```text
dfine-s-person/
|
+-- model.onnx
+-- README.md
+-- inspect_model.py
+-- test_runtime.py
+-- test_camera.py
+-- test_coco50.py
+-- test_coco2017.py
+-- evaluate_coco50.py
+-- evaluate_coco2017.py
+-- evaluate_coco2017_thresholds.py
|
+-- results/
```

Katalog `results/` zawiera lokalne wyniki eksperymentów i ewaluacji. Nie jest wymagany do uruchomienia aplikacji.

## 11. Zależności runtime

Do uruchomienia modelu w aplikacji wymagany jest:

- ONNX Runtime,
- OpenCV — obsługa obrazu i kamery,
- implementacja `DFineDetector` w projekcie PersonTracker.

Środowisko PyTorch nie jest wymagane podczas inferencji.

---

**Uwaga dotycząca pochodzenia:** model ONNX jest gotowym artefaktem wykorzystywanym przez aplikację. Oryginalny checkpoint PyTorch (`.pth`) nie jest przechowywany w tym katalogu. Informacje o modelu bazowym, danych treningowych i licencji pochodzą z deklaracji repozytorium źródłowego.