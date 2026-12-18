

[English](README.md) | **Polski**

# PersonTracker

**PersonTracker** to demonstracyjna aplikacja C++20 do wykrywania i śledzenia osób w czasie rzeczywistym na obrazie z kamery. Wykorzystuje model D-FINE-S Person uruchamiany przez ONNX Runtime oraz algorytm ByteTrack.

Aplikacja przechwytuje obraz z kamery, wykrywa widoczne na nim osoby i śledzi je pomiędzy kolejnymi klatkami, przypisując wykrytym obiektom identyfikatory (ID). Całe przetwarzanie odbywa się lokalnie na komputerze użytkownika.

Projekt koncentruje się na praktycznym pokazaniu, jak połączyć detekcję obiektów, inferencję modelu AI i śledzenie wielu obiektów w aplikacji C++.

## Funkcjonalności

- Przechwytywanie obrazu z kamery przy użyciu OpenCV.
- Wykrywanie osób za pomocą modelu D-FINE-S Person w formacie ONNX.
- Uruchamianie modelu przez ONNX Runtime z wykorzystaniem CPU.
- Śledzenie wielu osób jednocześnie przy użyciu ByteTrack.
- Przypisywanie i utrzymywanie identyfikatorów (ID) śledzonych obiektów.
- Odzyskiwanie tracków po krótkotrwałym braku detekcji.
- Oznaczanie chwilowo utraconych tracków statusem `LOST`.
- Usuwanie tracków po przekroczeniu dopuszczalnego czasu utraty.
- Wizualizacja bounding boxów, identyfikatorów i confidence.
- Wyświetlanie statystyk przetwarzania w czasie rzeczywistym.
- Wybór dostępnej kamery z poziomu menu terminalowego.

## Technologie

| Technologia | Zastosowanie |
|---|---|
| C++20 | Główny język programowania |
| OpenCV | Obsługa kamery i przetwarzanie obrazu |
| D-FINE-S Person | Detekcja osób |
| ONNX Runtime (CPU) | Uruchamianie modelu ONNX na procesorze |
| ByteTrack | Śledzenie obiektów i przypisywanie ID |
| CMake | Konfiguracja i budowanie projektu |
| vcpkg | Zarządzanie zależnościami C++ |
| Eigen3 | Operacje matematyczne |
| GoogleTest | Testy jednostkowe i integracyjne |

## Jak działa aplikacja?

Przetwarzanie obrazu odbywa się w następujących etapach:

1. Użytkownik wybiera kamerę z listy dostępnych urządzeń.
2. Aplikacja pobiera kolejną klatkę z kamery.
3. Obraz jest wstępnie przetwarzany zgodnie z wymaganiami modelu D-FINE-S.
4. Model uruchomiony przez ONNX Runtime wykonuje detekcję osób.
5. Wyniki modelu są dekodowane do postaci bounding boxów i wartości confidence.
6. Detekcje są przekazywane do ByteTrack.
7. Tracker dopasowuje nowe detekcje do istniejących tracków.
8. Aktualizowany jest stan tracków i przypisane im identyfikatory.
9. Wyniki są rysowane na obrazie.
10. Obliczane i wyświetlane są statystyki przetwarzania.

### Utrzymywanie identyfikatorów

ByteTrack umożliwia utrzymanie identyfikatora obiektu pomimo chwilowego braku odpowiadającej mu detekcji.

Przykładowe zachowanie:

- Osoba jest wykrywana – jej track ma status `TRACKED`.
- Detekcja osoby chwilowo znika – track może otrzymać status `LOST`.
- Osoba ponownie zostaje wykryta w dopuszczalnym czasie – tracker może odzyskać poprzedni ID.
- Osoba pozostaje niewidoczna zbyt długo – track zostaje usunięty.
- Ponowne wykrycie po usunięciu poprzedniego tracka może utworzyć nowy track z nowym ID.

Identyfikatory są identyfikatorami tracków w obrębie działania trackera. Aplikacja nie wykonuje rozpoznawania twarzy ani identyfikacji biometrycznej osób.

### Statystyki

Na obrazie z kamery wyświetlane są następujące informacje:

| Statystyka | Opis |
|---|---|
| FPS | Liczba przetwarzanych klatek na sekundę |
| Frame time | Czas przetwarzania klatki |
| Detections | Liczba detekcji w bieżącej klatce |
| Active tracks | Liczba aktywnych tracków |
| Lost tracks | Liczba chwilowo utraconych tracków |

Naciśnięcie klawisza `ESC` kończy działanie aplikacji.

## Model D-FINE-S Person

Projekt wykorzystuje model D-FINE-S Person przeznaczony do wykrywania ludzi.

Model jest przechowywany w repozytorium projektu:

```text
models/candidates/dfine-s-person/model.onnx
```

Jest to model ONNX w formacie FP32. Plik modelu stanowi wymagany artefakt projektu i nie jest generowany podczas standardowego budowania aplikacji.

### Pochodzenie i licencja modelu

Model został pobrany z repozytorium:

- Repozytorium: [obendidi/dfine-s-person-ONNX](https://huggingface.co/obendidi/dfine-s-person-ONNX)
- Rewizja: `e18f398081654877990b7f538eced3e060e49766`
- Licencja deklarowana przez repozytorium: Apache-2.0
- Model bazowy: D-FINE-S COCO
- Format: ONNX FP32

Według karty modelu do dostrajania wykorzystano dane Open Images, COCO oraz dane syntetyczne. Karta modelu wskazuje, że Objects365 nie był wykorzystywany.

Wybór modelu był związany również z wymaganiami licencyjnymi projektu. Początkowo rozważany model YOLOv8n był objęty licencją AGPL-3.0. Poszukiwaliśmy alternatywy umożliwiającej wykorzystanie modelu w aplikacji dystrybuowanej na własnej licencji, bez obowiązku udostępniania kodu źródłowego aplikacji na zasadach copyleft.

Licencja zadeklarowana przez repozytorium modelu nie zastępuje jednak weryfikacji praw do wszystkich wykorzystanych wag, danych i komponentów. Przed dystrybucją należy uwzględnić warunki licencyjne całego rozwiązania.

Więcej informacji o modelu, jego konfiguracji i wynikach ewaluacji znajduje się w:

```text
models/candidates/dfine-s-person/README.md
```

## Wymagania

### Użytkownik końcowy

Gotowy pakiet aplikacji jest przygotowywany dla:

- Windows 11 64-bit (x64).
- Komputera z dostępną kamerą.
- Obsługiwanego środowiska uruchomieniowego Windows.

Użytkownik końcowy nie musi instalować CMake, vcpkg, Visual Studio ani bibliotek developerskich. Wystarczy uruchomić przygotowany pakiet Release.

### Developer

Środowisko używane do rozwoju i testowania projektu:

- Windows 11 x64.
- Visual Studio 2022.
- MSVC z obsługą C++20.
- CMake 4.5.1.
- vcpkg.
- ONNX Runtime 1.32.0 (CPU).
- OpenCV 4.14.0.
- Eigen3 5.0.1.
- GoogleTest 1.18.0.

Zależności zarządzane przez vcpkg są określone w pliku `vcpkg.json`.

## Uruchomienie gotowej wersji

Przygotowany pakiet aplikacji znajduje się w katalogu `dist/`. Zawiera plik wykonywalny, wymagane biblioteki uruchomieniowe oraz model ONNX.

Pakiet jest przygotowywany dla Windows 11 x64. Przed publikacją lub dystrybucją warto dodatkowo sprawdzić go na niezależnym komputerze.

Uruchom aplikację z katalogu głównego repozytorium:

```powershell
.\dist\PersonTracker.exe
```

Aplikacja wyświetli menu dostępnych kamer. Po wybraniu urządzenia rozpocznie przechwytywanie obrazu i wyświetli wyniki detekcji oraz śledzenia.

Naciśnięcie `ESC` kończy działanie programu.

## Przygotowanie środowiska developerskiego

### 1. Visual Studio

Zainstaluj Visual Studio 2022 wraz z komponentami:

- Desktop development with C++.
- MSVC C++ build tools.
- Windows SDK.

### 2. CMake

Zainstaluj CMake i upewnij się, że polecenie `cmake` jest dostępne w terminalu.

Oficjalna strona: https://cmake.org/download/

### 3. vcpkg

vcpkg służy do pobierania i budowania zależności C++ używanych przez projekt.

Repozytorium i instrukcja instalacji:

https://github.com/microsoft/vcpkg

Przykładowa instalacja w PowerShell:

```powershell
git clone https://github.com/microsoft/vcpkg.git C:\work\dev\vcpkg

cd C:\work\dev\vcpkg

.\bootstrap-vcpkg.bat
```

Projekt korzysta z manifestu `vcpkg.json` i przypiętego baseline vcpkg. Nie należy samodzielnie aktualizować baseline bez sprawdzenia zgodności zależności.

### 4. ONNX Runtime

Projekt wykorzystuje prekompilowaną bibliotekę ONNX Runtime w wersji CPU dla Windows x64.

Oficjalne wydania i pliki do pobrania:

https://github.com/microsoft/onnxruntime/releases

Dokumentacja instalacji:

https://onnxruntime.ai/docs/install/

Wersja używana podczas przygotowania projektu:

```text
onnxruntime-win-x64-1.32.0
```

Rozpakuj pobraną bibliotekę w katalogu zależności, np.:

```text
C:\work\dev\onnxruntime-win-x64-1.32.0
```

Oczekiwana struktura zawiera między innymi:

```text
include/
lib/
lib/cmake/onnxruntime/
```

### 5. Zmienne środowiskowe

Przed konfiguracją projektu ustaw ścieżki do vcpkg i katalogu zależności.

Przykład dla bieżącej sesji PowerShell:

```powershell
$env:VCPKG_ROOT = 'C:\work\dev\vcpkg'
$env:DEPENDENCIES_ROOT = 'C:\work\dev'
```

`VCPKG_ROOT` wskazuje katalog instalacji vcpkg, a `DEPENDENCIES_ROOT` katalog zawierający ONNX Runtime.

Zmienne ustawione w ten sposób obowiązują w bieżącej sesji PowerShell i są dziedziczone przez uruchamiane z niej procesy.

## Budowanie projektu

Projekt wykorzystuje CMake Presets. Publiczna konfiguracja dla Windows to `windows-msvc`.

### Konfiguracja

Po ustawieniu zmiennych środowiskowych wykonaj:

```powershell
cmake --preset windows-msvc
```

CMake skonfiguruje projekt, a vcpkg pobierze i zainstaluje wymagane zależności.

Domyślny katalog kompilacji:

```text
out/build/windows-msvc
```

### Debug

Budowanie konfiguracji Debug:

```powershell
cmake --build --preset windows-debug --parallel 3
```

Uruchomienie aplikacji:

```powershell
.\out\build\windows-msvc\app\Debug\PersonTracker.exe
```

### Release

Budowanie konfiguracji Release:

```powershell
cmake --build --preset windows-release --parallel 3
```

Główny plik wykonywalny konfiguracji Release znajduje się w:

```text
out/build/windows-msvc/app/Release/PersonTracker.exe
```

## Testy

Projekt zawiera testy jednostkowe i integracyjne.

Testy obejmują między innymi:

- filtr Kalmana;
- przypisywanie detekcji do tracków;
- obliczanie kosztów asocjacji;
- algorytm Linear Assignment;
- cykl życia tracków;
- odzyskiwanie utraconych tracków;
- obsługę progów confidence;
- usuwanie zduplikowanych tracków;
- preprocessing obrazu;
- dekodowanie wyników modelu D-FINE-S.

Implementacja ByteTrack jest dodatkowo weryfikowana testami, a detektor posiada testy integracyjne wykorzystujące rzeczywisty model ONNX.

Uruchomienie testów dla Debug:

```powershell
ctest --test-dir out/build/windows-msvc -C Debug --output-on-failure
```

Uruchomienie testów dla Release:

```powershell
ctest --test-dir out/build/windows-msvc -C Release --output-on-failure
```

Należy jawnie podać katalog testów przez `--test-dir` oraz konfigurację przez `-C`, ponieważ projekt korzysta z generatora wielokonfiguracyjnego.

### Ograniczenia testów kamer

Dotychczasowe testy sprzętowe przeprowadzono z użyciem jednej kamery. Konfiguracja z wieloma kamerami nie została jeszcze praktycznie zweryfikowana.

Projekt przewiduje obsługę wielu kamer, jednak jej poprawność wymaga potwierdzenia na komputerze z więcej niż jednym urządzeniem.

## Targety budowania

Projekt udostępnia następujące presety budowania i targety CMake:

| Nazwa | Rodzaj | Zastosowanie |
|---|---|---|
| `windows-debug` | Build preset | Budowanie aplikacji w konfiguracji Debug |
| `windows-release` | Build preset | Budowanie aplikacji w konfiguracji Release |
| `dist` | CMake target | Przygotowanie pakietu dystrybucyjnego Release |
| `dist-clean` | CMake target | Usunięcie wygenerowanego pakietu dystrybucyjnego |

Budowanie Debug i Release:

```powershell
cmake --build --preset windows-debug --parallel 3
cmake --build --preset windows-release --parallel 3
```

Przygotowanie pakietu dystrybucyjnego:

```powershell
cmake --build --preset windows-release --target dist --parallel 3
```

Usunięcie pakietu dystrybucyjnego:

```powershell
cmake --build --preset windows-release --target dist-clean
```

Pakiet jest przygotowywany bezpośrednio w katalogu:

```text
dist/
```

Do dystrybucji przeznaczona jest konfiguracja Release.

## Architektura i zależności

Projekt został podzielony na moduły o określonej odpowiedzialności. Celem jest oddzielenie logiki aplikacji od obsługi platformy, detekcji, śledzenia i prezentacji wyników.

### Graf zależności targetów CMake

Poniższy schemat przedstawia zależności pomiędzy targetami CMake. Strzałka oznacza zależność targetu źródłowego od targetu docelowego.

```mermaid
flowchart TD
    App["PersonTracker<br/>(executable)"]

    Application["PersonTracker.Application<br/>(STATIC)"]
    CameraWin["PersonTracker.Camera.Windows<br/>(STATIC)"]
    CameraUnsupported["PersonTracker.Camera.Unsupported<br/>(STATIC)"]

    Platform["PersonTracker.Platform<br/>(STATIC)"]
    Detection["PersonTracker.Detection<br/>(STATIC)"]
    Tracking["PersonTracker.Tracking<br/>(STATIC)"]

    Common["PersonTracker.Common<br/>(INTERFACE)"]
    CameraDiscovery["PersonTracker.CameraDiscovery<br/>(INTERFACE)"]

    App --> Application
    App --> CameraWin
    App -. "poza Windows zamiast Camera.Windows" .-> CameraUnsupported

    Application --> Platform
    Application --> Detection
    Application --> Tracking
    Application --> CameraDiscovery

    Platform --> Tracking
    Tracking --> Common
    Detection --> Common

    CameraWin --> CameraDiscovery
    CameraUnsupported --> CameraDiscovery
```

Na Windows target `PersonTracker` korzysta z `PersonTracker.Camera.Windows`. Na pozostałych platformach wybierany jest `PersonTracker.Camera.Unsupported`.

`PersonTracker.Common` i `PersonTracker.CameraDiscovery` są targetami typu `INTERFACE`. Pozostałe wymienione biblioteki są budowane jako biblioteki statyczne (`STATIC`). Target `PersonTracker` jest plikiem wykonywalnym.

### Odpowiedzialność modułów

| Target / komponent | Odpowiedzialność |
|---|---|
| `PersonTracker` | Punkt wejścia aplikacji i uruchomienie głównego przepływu |
| `PersonTracker.Application` | Koordynacja działania aplikacji i połączenie poszczególnych etapów przetwarzania |
| `PersonTracker.Common` | Wspólne typy i elementy wykorzystywane przez inne moduły |
| `PersonTracker.CameraDiscovery` | Interfejsy i typy związane z enumeracją kamer |
| `PersonTracker.Camera.Windows` | Windowsowa implementacja enumeracji i obsługi urządzeń kamer |
| `PersonTracker.Camera.Unsupported` | Implementacja zastępcza dla platform bez obsługiwanej implementacji kamery |
| `PersonTracker.Detection` | Preprocessing obrazu, inferencja D-FINE-S i dekodowanie wyników |
| `PersonTracker.Tracking` | Śledzenie obiektów pomiędzy klatkami i zarządzanie cyklem życia tracków |
| `PersonTracker.Platform` | Komponenty platformowe i prezentacja wyników, w tym `DetectionView` |
| GoogleTest | Infrastruktura testowa |

### Zależności zewnętrzne

| Target | Zależności zewnętrzne |
|---|---|
| `PersonTracker.Tracking` | Eigen3, OpenCV |
| `PersonTracker.Detection` | OpenCV, ONNX Runtime |
| `PersonTracker.Platform` | OpenCV |
| `PersonTracker.Application` | OpenCV |
| `PersonTracker.Camera.Windows` | OpenCV Video I/O, biblioteki systemowe Windows |

Projekt wykorzystuje również GoogleTest do budowania testów jednostkowych i integracyjnych.

## Ograniczenia i znane problemy

### Wydajność i wykorzystanie CPU

PersonTracker wykorzystuje ONNX Runtime w wariancie CPU. Inferencja modelu D-FINE-S odbywa się zatem na procesorze, bez wykorzystania akceleracji GPU lub NPU.

Może to istotnie wpływać na wydajność, w szczególności na komputerach o mniejszej mocy obliczeniowej. Liczba przetwarzanych klatek na sekundę zależy od możliwości sprzętu i warunków pracy aplikacji.

Jest to jednak świadomy wybór projektowy. Głównym celem PersonTracker jest demonstracja, że zbudowanie aplikacji łączącej detekcję osób i śledzenie obiektów nie wymaga skomplikowanej infrastruktury ani uzależnienia od konkretnego rodzaju sprzętu. Wykorzystanie CPU pozwala ograniczyć wymagania sprzętowe i zwiększyć dostępność demonstracji dla szerszego grona odbiorców.

W docelowym systemie produkcyjnym warto rozważyć wykorzystanie akceleracji obliczeń ML przez GPU lub NPU. Mogłoby to znacząco poprawić wydajność inferencji i ograniczyć obciążenie CPU. Taka zmiana wymagałaby jednak odpowiedniego środowiska wykonawczego, sterowników i sprzętu obsługującego wybrany Execution Provider ONNX Runtime.

### Pozostałe ograniczenia

- Projekt jest rozwijany i testowany przede wszystkim na Windows 11 x64.
- Obsługa wielu kamer nie została jeszcze zweryfikowana sprzętowo.
- Menu terminalowe i integracja z warstwą systemu operacyjnego nie są w pełni łatwe do testowania automatycznego. Nie wszystkie interakcje z systemem operacyjnym są odizolowane za pomocą interfejsów.
- Priorytetem projektu jest demonstracja kompletnego procesu detekcji i śledzenia osób, a nie rozbudowany interfejs użytkownika.

Menu terminalowe zapewnia podstawową obsługę aplikacji, w tym wybór kamery. Rozbudowa interfejsu nie jest głównym celem projektu.

## Cel projektu

Głównym celem PersonTracker jest praktyczne pokazanie, jak szybko zbudować aplikację wykorzystującą computer vision i modele AI do wykrywania oraz śledzenia osób w obrazie z kamery.

Projekt łączy:

- przechwytywanie obrazu;
- inferencję modelu detekcji obiektów;
- przetwarzanie wyników modelu;
- algorytm śledzenia wielu obiektów;
- prezentację wyników w czasie rzeczywistym.

Wybór CPU zamiast akceleratorów sprzętowych jest częścią tego podejścia: demonstracja ma być możliwa do uruchomienia na szerokim zakresie komputerów, a nie tylko na urządzeniach wyposażonych w określony GPU lub NPU.

Istotnymi założeniami są modularna architektura, testowalność kodu i rozdzielenie odpowiedzialności pomiędzy poszczególne komponenty.

## Licencja

Informacje o licencji projektu oraz wymaganych informacjach dotyczących wykorzystanych komponentów zewnętrznych powinny być dostępne w plikach licencyjnych repozytorium.

Każdy komponent zewnętrzny, w tym model i jego wagi, podlega własnym warunkom licencyjnym. Korzystanie i redystrybucja powinny odbywać się zgodnie z tymi warunkami.

