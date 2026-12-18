# PersonTracker

**Lokalny system detekcji i śledzenia osób w czasie rzeczywistym**, wykorzystujący kamerę, model D-FINE-S Person oraz algorytm ByteTrack.

PersonTracker przetwarza obraz z kamery, wykrywa osoby i śledzi je pomiędzy kolejnymi klatkami, przypisując każdemu trackowi identyfikator (ID). Aplikacja działa lokalnie na komputerze użytkownika.

## Funkcjonalności

- Przechwytywanie obrazu z kamery przy użyciu OpenCV.
- Detekcja osób z wykorzystaniem modelu D-FINE-S Person uruchamianego przez ONNX Runtime.
- Śledzenie wielu osób jednocześnie przy użyciu ByteTrack.
- Przypisywanie identyfikatorów (ID) wykrytym osobom.
- Utrzymywanie identyfikatorów pomiędzy kolejnymi klatkami.
- Odzyskiwanie tracków po krótkotrwałym przesłonięciu osoby.
- Oznaczanie tracków, dla których chwilowo nie znaleziono odpowiadającej detekcji, statusem `LOST`.
- Usuwanie tracków po przekroczeniu dopuszczalnego czasu utraty.
- Wizualizacja bounding boxów, ID i confidence na obrazie z kamery.
- Wyświetlanie statystyk przetwarzania w czasie rzeczywistym.

## Technologie

| Technologia | Zastosowanie |
|---|---|
| C++20 | Główny język programowania |
| OpenCV | Obsługa kamery i przetwarzanie obrazu |
| D-FINE-S Person | Detekcja osób |
| ONNX Runtime | Uruchamianie modelu ONNX |
| ByteTrack | Śledzenie obiektów i przypisywanie ID |
| CMake | Konfiguracja i budowanie projektu |
| vcpkg | Zarządzanie zależnościami C++ |
| GoogleTest | Testy jednostkowe i integracyjne |

## Przechwytywanie obrazu

Aplikacja wykorzystuje OpenCV do przechwytywania obrazu z kamery.

Domyślnie otwierane jest urządzenie o indeksie `0`:

```cpp
PersonTracker::Camera camera(0);
```

Indeks `0` oznacza pierwszą kamerę udostępnianą przez system OpenCV. W przypadku korzystania z innego urządzenia indeks kamery można zmienić w kodzie aplikacji.

## Jak działa aplikacja?

Przetwarzanie obrazu odbywa się w następujących etapach:

1. Pobranie klatki z kamery.
2. Wstępne przetworzenie obrazu zgodnie z wymaganiami modelu D-FINE-S.
3. Przekazanie obrazu do modelu D-FINE-S uruchomionego przez ONNX Runtime.
4. Dekodowanie wyników modelu i wyznaczenie bounding boxów oraz confidence.
5. Przekazanie detekcji do ByteTrack.
6. Dopasowanie detekcji do istniejących tracków.
7. Aktualizacja stanu tracków i przypisanych identyfikatorów.
8. Narysowanie wyników na obrazie.
9. Obliczenie i wyświetlenie statystyk.

### Utrzymywanie identyfikatorów

ByteTrack pozwala zachować identyfikator osoby pomimo chwilowego braku detekcji.

Przykładowe zachowanie:

- Osoba jest widoczna – track otrzymuje status `TRACKED`.
- Osoba zostaje chwilowo przesłonięta – track otrzymuje status `LOST`.
- Osoba ponownie staje się widoczna w dopuszczalnym czasie – tracker może odzyskać poprzedni ID.
- Osoba pozostaje niewidoczna zbyt długo – track zostaje usunięty.
- Ponowne wykrycie osoby po usunięciu poprzedniego tracka skutkuje utworzeniem nowego tracka z nowym ID.

### Statystyki

Aplikacja wyświetla na obrazie:

| Statystyka | Opis |
|---|---|
| FPS | Liczba przetwarzanych klatek na sekundę |
| Frame time | Czas przetwarzania klatki |
| Detections | Liczba detekcji D-FINE-S w bieżącej klatce |
| Active tracks | Liczba aktywnych tracków |
| Lost tracks | Liczba chwilowo utraconych tracków |

## Wymagania

Projekt jest rozwijany i testowany w środowisku:

- Windows 11
- Visual Studio 2022
- MSVC
- C++20
- CMake
- vcpkg
- ONNX Runtime

Wymagana jest również kamera oraz model D-FINE-S Person w formacie ONNX.

## Model D-FINE-S Person

Model ONNX jest wymagany do uruchomienia detekcji.

Domyślna ścieżka używana przez aplikację i testy integracyjne:

```text
models/candidates/dfine-s-person/model.onnx
```

Model jest przechowywany w repozytorium Git, ponieważ stanowi wymagany artefakt projektu. Nie należy traktować go jako pliku generowanego podczas standardowego budowania aplikacji.

Informacje o modelu, jego pochodzeniu, licencji, konfiguracji wejścia i wyjścia oraz wynikach ewaluacji znajdują się w:

```text
models/candidates/dfine-s-person/README.md
```

## Budowanie projektu

Projekt wykorzystuje CMake i konfigurację presetów.

Przykładowe budowanie w środowisku Windows:

```powershell
cmake --build --preset windows-debug
```

Po poprawnym zakończeniu kompilacji plik wykonywalny znajduje się w katalogu:

```text
out/build/windows-msvc/Debug/PersonTracker.exe
```

## Uruchamianie

Po zbudowaniu projektu i podłączeniu kamery można uruchomić aplikację:

```powershell
.\out\build\windows-msvc\Debug\PersonTracker.exe
```

Aplikacja rozpocznie przechwytywanie obrazu z kamery o indeksie `0` i wyświetli wyniki detekcji oraz śledzenia.

Naciśnięcie klawisza `ESC` kończy działanie programu.

## Testy

Projekt zawiera testy jednostkowe obejmujące między innymi:

- filtr Kalmana,
- przypisywanie detekcji do tracków,
- obliczanie kosztów asocjacji,
- algorytm Linear Assignment,
- cykl życia tracków,
- odzyskiwanie utraconych tracków,
- obsługę progów confidence,
- usuwanie zduplikowanych tracków,
- preprocessing obrazu,
- dekodowanie wyników modelu D-FINE-S.

Implementacja ByteTrack jest dodatkowo weryfikowana pod kątem zgodności z oryginalnym algorytmem. Detektor D-FINE-S posiada również testy integracyjne wykorzystujące rzeczywisty model ONNX.

## Cel projektu

PersonTracker jest projektem demonstracyjnym, którego celem jest praktyczne połączenie technologii computer vision, inferencji modeli AI i algorytmów śledzenia obiektów w aplikacji C++ działającej lokalnie.

Projekt rozwijany jest z naciskiem na modularną architekturę, testowalność kodu i kontrolę nad poszczególnymi etapami przetwarzania obrazu.