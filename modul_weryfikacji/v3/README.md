# Weryfikacja predykcji znaków drogowych – CNN V3

[README całego projektu](../../README.md) · [Spis wersji modułu](../README.md) · [V2 – wersja archiwalna](../v2/readme.md)

**Ta instrukcja jest przeznaczona również dla osoby, która pobrała projekt pierwszy raz na nowym komputerze.** Nie zakłada zainstalowanego Pythona, Gita, bibliotek ani rozpakowanej bazy zdjęć.

Moduł ocenia wiarygodność odpowiedzi CNN rozpoznającego 94 klasy znaków drogowych. Dostępne są decyzje **ACCEPT**, **WARN**, **REJECT**, predykcja pojedynczego zdjęcia, Grad-CAM, testy zbiorowe i analiza kalibracji. **Nie należy utożsamiać ACCEPT z gwarancją poprawnej klasy.**

> **Ważne:** polecenia w instrukcji są dla **Windows PowerShell**. Wykonuj kolejne kroki w podanej kolejności, a gdy test kontrolny nie wyjdzie — nie przechodź dalej. Projekt może znajdować się na C:, D: lub innym dysku; **nie zmieniaj nazw folderów wewnątrz repozytorium**.

## 0. Pierwsze uruchomienie na czystym komputerze

### Krok 0.1. Pobierz i **wypakuj repozytorium** (bez instalowania Gita)

1. Otwórz [repozytorium RecognitionSystem](https://github.com/DavidLesniak/RecognitionSystem) w przeglądarce.
2. Wybierz **Code → Download ZIP** i zapisz archiwum.
3. W Eksploratorze plików kliknij pobrany ZIP prawym przyciskiem myszy → **Wyodrębnij wszystkie**. **Nie uruchamiaj skryptów bezpośrednio z okna ZIP.**
4. Otwórz rozpakowany folder, w którym widać `requirements.txt`, `app.py`, `modul_CNN`, `modul_weryfikacji` i inne pliki projektu.
5. Kliknij pasek adresu Eksploratora, wpisz `powershell` i naciśnij Enter. PowerShell otworzy się **w dokładnie tym folderze**, niezależnie od jego nazwy lub litery dysku.

Jeśli masz już Git, możesz zamiast ZIP użyć `git clone https://github.com/DavidLesniak/RecognitionSystem.git`, ale nie jest to wymagane przy pobieraniu przez przeglądarkę.

**Zanim wykonasz jakiekolwiek `cd`, sprawdź folder projektu:**

```powershell
Get-Location
Get-ChildItem -Name
Test-Path .\modul_weryfikacji\v3\test_reguly_weryfikacji_v3.py
```

Ostatnie polecenie **musi zwrócić `True`**. Jeśli zwraca `False`, nie jest to jeszcze problem z bazą zdjęć ani TensorFlow: znajdujesz się w złym folderze albo repozytorium zostało rozpakowane nieprawidłowo. Możesz wyszukać skrypt:

```powershell
Get-ChildItem -Recurse -File -Filter test_reguly_weryfikacji_v3.py |
    Select-Object FullName
```

Jeśli znajdziesz go np. w dodatkowym podfolderze `RecognitionSystem-main`, przejdź do **katalogu zawierającego `app.py` i `requirements.txt`**. Jeśli nie zostanie znaleziony — ponownie sprawdź archiwum ZIP i zawartość pobranego repozytorium.

### Krok 0.2. Zainstaluj Python 3.12 (jeśli go jeszcze nie ma)

Pobierz instalator **Python 3.12.10, Windows installer (64-bit)** z [oficjalnej strony Python.org](https://www.python.org/downloads/release/python-31210/). Podczas instalacji włącz **Add Python to environment variables / Add Python to PATH** (jeśli opcja jest dostępna), zachowaj pip i obsługę Tkinter. Po instalacji **otwórz nowe okno PowerShell**.

Sprawdź:

```powershell
py -3.12 --version
python --version
```

Wystarczy, że **jedno z tych poleceń** poprawnie pokaże Python 3.12.x. Komunikat „nie znaleziono Python; uruchom bez argumentów, aby zainstalować” oznacza, że `python` odwołuje się do aliasu Windows lub interpreter nie jest widoczny w PATH. To **nie jest błąd skryptów projektu**. W takiej sytuacji użyj działającego `py -3.12` albo popraw instalację Pythona. Jeśli zainstalowałeś Python w niestandardowym folderze, możesz użyć pełnej ścieżki do `python.exe`.

### Krok 0.3. Utwórz `.venv` w głównym folderze projektu

**Pozostań w folderze z `requirements.txt`.** Uruchom **jedno** z poleceń, zależnie od tego, które działa:

```powershell
py -3.12 -m venv .venv
```

albo, jeśli działa `python --version`:

```powershell
python -m venv .venv
```

Jeśli interpreter został zainstalowany np. w `D:\Tools\python.exe`, możesz zamiast tego użyć `& "D:\Tools\python.exe" -m venv .venv`.

Sprawdź środowisko projektu:

```powershell
& .\.venv\Scripts\python.exe --version
& .\.venv\Scripts\python.exe -m pip --version
```

Oczekujemy Pythona 3.12 oraz ścieżki do pip wewnątrz `.venv`. **Dalsze polecenia korzystają z `.venv` i nie wymagają działania gołego polecenia `python`.** Nie trzeba aktywować środowiska przez `Activate.ps1`.

### Krok 0.4. Zainstaluj biblioteki

Dla całej aplikacji (CNN, YOLO, weryfikacja i interfejs) użyj **z głównego folderu projektu**:

```powershell
& .\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
& .\.venv\Scripts\python.exe -m pip check
```

Instalacja obejmuje duże biblioteki TensorFlow i PyTorch. Po zakończeniu `pip check` powinien wypisać `No broken requirements found.`

### Krok 0.5. Dopiero teraz przejdź do modułu V3

```powershell
Set-Location .\modul_weryfikacji\v3
```

Ta komenda ma sens **dopiero po uzyskaniu `True` w kroku 0.1**. Jeżeli folder nie istnieje, wróć do sprawdzania rozpakowanego repozytorium — rozpakowywanie bazy zdjęć nie naprawi braku folderu z kodem.

## 1. Szybki test reguł — **bez rozpakowywania zdjęć**

W folderze `modul_weryfikacji\v3` uruchom:

```powershell
& ..\..\.venv\Scripts\python.exe .\test_reguly_weryfikacji_v3.py
```

Oczekiwany rezultat: **9 testów oraz `OK`**. Ten test korzysta z przykładowych wartości i **nie wymaga modelu ani bazy zdjęć**.

Możesz również sprawdzić kalibrację, **jeśli** w `v3` jest już dołączony plik `wyniki_testu_v3.csv`:

```powershell
Test-Path .\wyniki_testu_v3.csv
& ..\..\.venv\Scripts\python.exe .\analiza_kalibracji_v3.py
```

Wynik referencyjny: **4298 zdjęć, ECE 0,00894 (0,89 p.p.)**. Jeśli CSV nie ma, pomiń analizę kalibracji do momentu wygenerowania wyników testu w sekcji 5.

## 2. Przygotowanie modelu i zdjęć — przed testami CNN i Grad-CAM

Test jednostkowy z sekcji 1 działa bez zdjęć. **Predykcja pojedynczego znaku, pełna analiza, walidacja i Grad-CAM wymagają rozpakowania danych oraz dostępnego modelu `.keras`.**

### Krok 2.1. Oczekiwana struktura folderów

```text
RecognitionSystem-main/           # nazwa samego folderu może być inna
├── requirements.txt
├── .venv/                     
├── modul_CNN/
│   └── model_cnn_gotowy/
│       └── v3/
│           └── znaki/
│               └── best_cnn_znaki_v3.keras
├── modul_weryfikacji/
│   └── v3/
│       ├── README.md
│       ├── test_reguly_weryfikacji_v3.py
│       ├── pierwsza_predykcja_v3.py
│       ├── analiza_testu_v3.py
│       ├── demo_grad_cam_v3.py
│       └── ...
├── PTSD_znaki_zbalansowane.zip.001
├── PTSD_znaki_zbalansowane.zip.002
└── PTSD_znaki_zbalansowane/   # folder po wypakowaniu obu części
    ├── etykiety_znaki.csv
    ├── train/
    │   ├── A-1/
    │   └── ...
    └── test/
        ├── A-1/
        ├── C-9/
        └── ...
```

**Nie kopiuj modelu ani bazy zdjęć do folderu `modul_weryfikacji/v3`.** Skrypty wyznaczają ścieżki na podstawie położenia plików `.py`.

### Krok 2.2. Rozpakuj dane z podzielonego archiwum

1. Sprawdź w **głównym folderze repozytorium**, czy masz **obie części**: `PTSD_znaki_zbalansowane.zip.001` i `PTSD_znaki_zbalansowane.zip.002`.
2. Jeśli nie masz programu, pobierz [7-Zip z oficjalnej strony](https://www.7-zip.org/).
3. Trzymaj obie części w tym samym folderze. W 7-Zip otwórz **plik `.001`**, nie `.002`.
4. Kliknij **Wypakuj**. Jako folder docelowy wybierz **główny folder projektu** (z `app.py` i `requirements.txt`).
5. Jeżeli w archiwum już jest folder `PTSD_znaki_zbalansowane`, **nie twórz drugiego folderu o tej nazwie** jako katalogu docelowego. Po rozpakowaniu `train`, `test` i `etykiety_znaki.csv` mają znajdować się bezpośrednio w `PTSD_znaki_zbalansowane`.

Jeśli części archiwum nie znajdują się w pobranej kopii, trzeba uzyskać komplet plików od zespołu. Sam skrypt nie pobiera ich automatycznie.

### Krok 2.3. Sprawdź model i dane

**Jesteś w folderze `modul_weryfikacji/v3`.** Wpisz po kolei:

```powershell
Test-Path ..\..\modul_CNN\model_cnn_gotowy\v3\znaki\best_cnn_znaki_v3.keras -PathType Leaf
Test-Path ..\..\PTSD_znaki_zbalansowane\etykiety_znaki.csv -PathType Leaf
Test-Path ..\..\PTSD_znaki_zbalansowane\test -PathType Container
Test-Path -LiteralPath '..\..\PTSD_znaki_zbalansowane\test\A-1\2019_0719_142601_003 0157_0.jpg'
(Get-ChildItem ..\..\PTSD_znaki_zbalansowane\train -Directory).Count
```

Oczekiwane rezultaty: **`True`, `True`, `True`, `True`, `94`**. Jeśli którykolwiek z pierwszych czterech wyników jest `False`, sprawdź strukturę z kroku 2.1, zanim przejdziesz dalej.

Model używa obrazów RGB **128 × 128** i ma własną warstwę `Rescaling`. **Nie dziel ręcznie pikseli przez 255.** Nazwy folderów klas w `train` muszą pozostać bez zmian; indeksy wyników CNN odpowiadają alfabetycznemu porządkowi tych folderów. CSV ma kolumny `Znak` i `Etykieta` rozdzielone średnikiem.

### Krok 2.4. Sprawdź biblioteki dla demonstracji

```powershell
& ..\..\.venv\Scripts\python.exe -c "import tensorflow, numpy, PIL, tkinter; print('Import OK')"
```

Oczekiwany rezultat: `Import OK`.

---

### Najczęstsze problemy na nowym laptopie

| Problem                                                            | Co sprawdzić                                                                                                                                                 |
| ------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `Set-Location ... modul_weryfikacji\v3 ... does not exist`         | **Zła lokalizacja lub brak skryptów w wypakowanym projekcie.** Wróć do kroku 0.1 i wyszukaj plik `test_reguly_weryfikacji_v3.py`. To nie jest problem zdjęć. |
| `nie znaleziono Python`                                            | Zainstaluj Python 3.12 albo użyj działającego `py -3.12`. Potem wywołuj `python.exe` ze środowiska `.venv` (krok 0.2–0.3).                                   |
| `No module named tensorflow`                                       | Nie zainstalowano zależności **w tym `.venv`**. Wróć do kroku 0.4.                                                                                           |
| `File not found: ...best_cnn_znaki_v3.keras`                       | Brak modelu lub niewłaściwy układ folderów; sprawdź krok 2.3.                                                                                                |
| `FileNotFoundError: ...train`, `...test` albo `etykiety_znaki.csv` | Archiwum danych jest nierozpakowane albo powstał podwójny folder; sprawdź krok 2.2–2.3.                                                                      |
| `Activate.ps1 cannot be loaded`                                    | Aktywacja nie jest potrzebna. Używaj poleceń z `& ..\..\.venv\Scripts\python.exe`.                                                                           |

---

## 3. Sprawdzenie pojedynczego zdjęcia

```powershell
& ..\..\.venv\Scripts\python.exe .\pierwsza_predykcja_v3.py
```

Skrypt wybiera pierwsze zdjęcie z posortowanej listy plików w `test`. Porównaj prawdziwą klasę odczytaną z nazwy folderu z klasą przewidzianą przez CNN. W terminalu zobaczysz też trzy najwyższe wyniki Softmax oraz miary pewności. W pomiarze referencyjnym, odtworzonym również na nowym komputerze, model rozpoznał pierwszy znak A-1 poprawnie.

### Demonstracja z mapą Grad-CAM

```powershell
& ..\..\.venv\Scripts\python.exe .\demo_grad_cam_v3.py
```

1. Po uruchomieniu sprawdź przykład **A-1**. Po lewej widać zdjęcie testowe, pośrodku przykładowe zdjęcie z folderu treningowego przewidzianej klasy, a po prawej mapę dla tej klasy.
2. Kliknij **Pokaż C-10**. W zapisanym pomiarze referencyjnym CNN wskazał B-36, a moduł zwrócił ACCEPT. Sprawdź ten wynik w swojej kopii demonstracji: konkretna predykcja może zależeć od zdjęcia i wersji modelu. Przykład pokazuje, że wysoka pewność może towarzyszyć pomyłce.
3. Kliknij **Otwórz zdjęcie…** i wybierz własne zdjęcie pojedynczego znaku. Przy takim wyborze samodzielnie porównaj wynik ze znakiem na zdjęciu.

Program przy starcie otwiera plik `test/A-1/2019_0719_142601_003 0157_0.jpg` ze zbioru PTSD. Jeśli używasz innej kopii zbioru, sprawdź nazwy plików w liście `EXAMPLES`. Zmiana zdjęcia może zmienić wynik demonstracji.

Skrypt `demo_grad_cam_v3.py` sam oblicza mapę w funkcji `predict`. Osobny plik `grad_cam.py` udostępnia funkcję `grad_cam` do użycia w innych programach. Domyślnie wybiera ostatnią warstwę Conv2D i zwraca indeks klasy, wektor prawdopodobieństw oraz mapę. Samo uruchomienie tego pliku nie otwiera okna.

Na kolorowej mapie fiolet oznacza słabsze, a żółty i czerwony silniejsze dodatnie wskazania dla przewidzianej klasy. Intensywność jest skalowana osobno dla każdego zdjęcia. Komunikat o braku dodatnich wskazań oznacza, że dla wybranej warstwy nie uzyskano dodatnich wartości mapy.

Wersję z wyborem zdjęcia i podglądem przykładu klasy, bez mapy Grad-CAM, uruchom poniższym poleceniem.

```powershell
& ..\..\.venv\Scripts\python.exe .\demo_weryfikacji_v3_z_wyborem.py
```

## 4. Jak odczytać decyzję

- **Confidence** to najwyższa wartość Softmax.
- **Margin** to różnica między pierwszym a drugim najwyższym wynikiem Softmax.
- **Entropy** to entropia Shannona rozkładu Softmax obliczona z logarytmem naturalnym. Niższa wartość oznacza większą koncentrację wyniku na niewielu klasach.

| Decyzja | Reguła                                                         | Interpretacja                                   |
| ------- | -------------------------------------------------------------- | ----------------------------------------------- |
| ACCEPT  | confidence ≥ 0,97 **i** margin ≥ 0,95 **i** entropy ≤ 0,12     | Wynik spełnia wszystkie progi akceptacji.       |
| REJECT  | confidence < 0,90 **lub** margin < 0,70 **lub** entropy > 0,50 | Moduł odrzuca wynik automatycznej klasyfikacji. |
| WARN    | Pozostałe przypadki                                            | Wynik wymaga sprawdzenia.                       |

`reguly_weryfikacji_v3.py` udostępnia funkcję `verify_prediction`, która stosuje powyższe progi. `ocena_predykcji_v3.py` udostępnia funkcję `evaluate_prediction`, która sprawdza wektor Softmax jednego zdjęcia, wyznacza indeks klasy i trzy miary oraz zwraca decyzję.

Aby przetestować `ocena_predykcji_v3.py` bez zdjęć, podaj przykładowy wektor Softmax. Polecenie wymaga NumPy i powinno wypisać `ACCEPT`.

```powershell
& ..\..\.venv\Scripts\python.exe -c "from ocena_predykcji_v3 import evaluate_prediction; print(evaluate_prediction([0.99, 0.01])['decision'])"
```

## 5. Powtórzenie analizy na zbiorze PTSD

Jeśli chcesz korzystać z dołączonych plików CSV, nie musisz ponownie uruchamiać CNN. Skrypty `analiza_progow_v3.py` oraz `modul_decyzyjny_v3.py` czytają `wyniki_walidacji_v3.csv` z folderu V3. Uruchamiaj je za pomocą Pythona z przygotowanego środowiska `.venv`.

Wyniki CSV są zapisywane obok skryptów z separatorem `;`. Kolejne uruchomienie skryptu zapisującego CSV zastępuje jego poprzedni wynik. Mając już odpowiednie pliki CSV, można od razu uruchomić skrypty, które je odczytują.

### Walidacja i dobór progów

```powershell
& ..\..\.venv\Scripts\python.exe .\analiza_walidacji_v3.py
& ..\..\.venv\Scripts\python.exe .\analiza_progow_v3.py
& ..\..\.venv\Scripts\python.exe .\modul_decyzyjny_v3.py
```

| Skrypt                    | Co sprawdza                                                                                                                | Wynik                      |
| ------------------------- | -------------------------------------------------------------------------------------------------------------------------- | -------------------------- |
| `analiza_walidacji_v3.py` | Odtwarza podzbiór walidacyjny z 20% zdjęć z folderu `train` przy `seed=13`. Oblicza predykcje i porównuje je z etykietami. | `wyniki_walidacji_v3.csv`  |
| `analiza_progow_v3.py`    | Na podstawie wyników walidacji porównuje progi i pokazuje, ile poprawnych i błędnych wyników przepuszczają.                | Zestawienie w terminalu    |
| `modul_decyzyjny_v3.py`   | Odczytuje bezpośrednio `wyniki_walidacji_v3.csv` i stosuje reguły z `reguly_weryfikacji_v3.py`.                            | `decyzje_walidacji_v3.csv` |

Aby odtworzyć podział, użyj tej samej zawartości folderu treningowego co podczas treningu V3. W pomiarze referencyjnym, odtworzonym na nowym komputerze, na 9885 zdjęciach uzyskano 9628 decyzji ACCEPT, 115 WARN i 142 REJECT.

### Test i kalibracja

```powershell
& ..\..\.venv\Scripts\python.exe .\analiza_testu_v3.py
& ..\..\.venv\Scripts\python.exe .\analiza_kalibracji_v3.py
```

1. `analiza_testu_v3.py` sprawdza model i ustalone reguły na zdjęciach z osobnego folderu `test`. Zapisuje wyniki dla każdego zdjęcia do `wyniki_testu_v3.csv` (nadpisuje poprzednią zawartość pliku).
2. `analiza_kalibracji_v3.py` odczytuje ten CSV. Dzieli predykcje na 10 przedziałów pewności i wyświetla w terminalu średnią pewność oraz trafność w każdym przedziale. ECE jest średnią bezwzględnych różnic między tymi wartościami, ważoną liczbą zdjęć w przedziałach.

| Wynik referencyjny CNN V3                  | Wartość             |
| ------------------------------------------ | -------------------:|
| Zdjęcia testowe                            | 4298                |
| Zgodność z etykietami                      | 97,95%              |
| Predykcje ACCEPT                           | 4096                |
| Błędne predykcje w ACCEPT                  | 11                  |
| Błędne predykcje oznaczone WARN lub REJECT | 77 z 88             |
| ECE                                        | 0,00894 (0,89 p.p.) |

Powyższe wyniki zostały odtworzone na nowym komputerze dla tego samego modelu i zbioru danych. **„Zgodność z etykietami”** oznacza porównanie wyniku CNN z etykietą katalogu, a nie niezależną ręczną kontrolę każdego znaku. Decyzja `ACCEPT` oznacza spełnienie progów pewności, **nie gwarancję poprawności klasyfikacji**. Sam wynik testu nie przesądza również o całkowitej niezależności próbek treningowych i testowych.
