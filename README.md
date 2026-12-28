# RecognitionSystem

RecognitionSystem to projekt inżynierski dotyczący klasyfikacji polskich znaków
drogowych i oceny wiarygodności predykcji. Aplikacja pozwala edytować zdjęcie
znaku i sprawdzić, jak model klasyfikuje aktualny obraz.

## Gotowa aplikacja dla Windows 11 x64

Pobierz [RecognitionSystem-1.0.0-Windows-x64.zip](https://github.com/DavidLesniak/RecognitionSystem/releases/download/v1.0.0/RecognitionSystem-1.0.0-Windows-x64.zip).
Rozpakuj cały ZIP i otwórz `RecognitionSystem.exe`. Katalog `_internal` musi pozostać obok programu.
Obliczenia odbywają się na CPU. Pierwsze rozpoznanie wczytuje modele. Przykłady znajdziesz w folderze `Demo`.
Historia i miniatury są przechowywane w `%LOCALAPPDATA%\RecognitionSystem\history.sqlite3`.

Wybierz **Wczytaj zdjęcie**, otwórz plik z folderu `Demo` i kliknij **Rozpoznaj znaki**.

## Uruchomienie z kodu źródłowego na Windows

[Budowanie i testowanie wydania CPU](windows/README.md)


Wymagania: Python 3.12 i Git. Poniższe polecenia są przeznaczone dla PowerShell na Windows.

```powershell
git clone https://github.com/DavidLesniak/RecognitionSystem.git
cd RecognitionSystem
git switch --detach v1.0.0
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Jeśli repozytorium i zależności są już na komputerze, przy kolejnym uruchomieniu
wystarczy wykonać ostatnie polecenie w folderze `RecognitionSystem`. Skrypt
`check_environment.py` pozwala sprawdzić używany interpreter i import OpenCV:

```powershell
.\.venv\Scripts\python.exe check_environment.py
```

## Rozpoznawanie znaków

Kliknij **Wczytaj zdjęcie**, wybierz zdjęcie ulicy lub zbliżenie znaku i kliknij **Rozpoznaj znaki**.
YOLO v3 szuka znaków, a CNN v7 i weryfikator v7 oceniają każdy wycinek.
Wariant `empty` uruchamia YOLO v1 wyłącznie przy braku ramek po wszystkich próbach v3.
Oba detektory stosują wejście 960 i próg 0,25. Gdy nie ma ramek lub każda ma dłuższy bok poniżej
64 pikseli, aplikacja ponawia detekcję na białym tle 1103 × 897, najpierw do 63%, potem do
50% wysokości. Zachowuje wcześniejsze ramki i pomija nowe o IoU > 0,50 z już znalezionymi.
Propozycje v1 są sprawdzane od najwyższej pewności detekcji. Pomijane są ramki o IoU ≥ 0,30 z już
przyjętą ramką. Pozostałe wymagają zgodnej klasy i dwóch ocen ACCEPT dla wycinka oraz wycinka
z marginesem 8% na stronę. Wynik v3 z oceną WARN lub REJECT nie uruchamia v1.

Kliknij ramkę lub miniaturę, aby zobaczyć nazwę znaku, miary CNN
i pewność detekcji YOLO.

Gdy po obu etapach nie pozostanie żadna ramka, aplikacja sprawdza, czy w centrum zdjęcia widać duży
kształt o cechach tarczy znaku. Jeśli tak, CNN klasyfikuje całe zdjęcie, a panel
oznacza wynik jako zbliżenie. Gdy oba sprawdzenia nic nie znajdą, aplikacja
wyświetla „Brak rozpoznania”. Ocena CNN dotyczy proponowanej klasy znaku.

Przełącznik **Mapa Grad-CAM** zaznacza obszary wspierające wybraną klasę.
**Filtry** działają na bieżącym obrazie. Po edycji zdjęcia kliknij **Rozpoznaj znaki**,
a po edycji wycinka wybranego z ramki kliknij **Klasyfikuj wycinek**.

Zakładka **Statystyki** pokazuje wyniki CNN v7 na 4323 wycinkach testowych. Każdy wiersz macierzy odpowiada prawdziwej klasie, a kolumna klasie
przewidzianej. Puste komórki mają wartość zero.

[Zdjęcia do demonstracji, zrzuty aplikacji i źródła](docs/scene-demo/README.md)

## Edycja zdjęć

Po wczytaniu zdjęcia pod podglądem widać nazwę pliku i wymiary obrazu.
Po prawej, pod wynikiem rozpoznania, kliknij „Filtry obrazu”, aby rozwinąć ustawienia.

Ustaw jasność, kontrast, nasycenie, gamma, wyostrzanie, odszumianie lub
lokalną poprawę kontrastu (CLAHE). Podgląd odświeża się automatycznie po krótkiej
przerwie w zmianie ustawień. Gamma poniżej 1 rozjaśnia zdjęcie.
„Przywróć oryginał” resetuje filtry. Każde przeliczenie zaczyna się od oryginału.

„Zapisz wynik” zapisuje obraz PNG w pełnej rozdzielczości i plik JSON o tej samej
nazwie. JSON zawiera ustawienia filtrów, identyfikator źródła i wersje bibliotek,
co ułatwia odtworzenie edycji. Zapis jest dostępny po przeliczeniu podglądu.

## Klasyfikacja i weryfikacja

Wczytaj zdjęcie znaku i kliknij „Rozpoznaj znaki”. Panel „Wynik rozpoznania”
pokazuje kod i nazwę znaku, ocenę wiarygodności oraz pewność, margines i entropię
dla obrazu widocznego w podglądzie. Przy `WARN` lub `REJECT` aplikacja
pokazuje też drugi najbardziej prawdopodobny znak i jego wynik. Po zmianie
zdjęcia lub filtrów kliknij przycisk ponownie, aby obliczyć nowe wyniki.

Aplikacja używa zapisanego modelu CNN v7 z 96 klasami. Przed predykcją
adapter przygotowuje dla modelu obraz RGB o rozmiarze 160 × 160 pikseli.
Nazwy znaków są odczytywane z [pliku etykiet](modul_CNN/model_cnn_gotowy/v7/etykiety_znaki.csv).

Weryfikator modelu v7 bierze pod uwagę pewność modelu, różnicę między
dwoma najwyższymi prawdopodobieństwami oraz entropię, która rośnie, gdy model
rozkłada prawdopodobieństwo na więcej klas.

| Ocena | Kiedy się pojawia |
| --- | --- |
| `ACCEPT` | Pewność ≥ 97%, różnica ≥ 99 punktów procentowych **i** entropia ≤ 0,12. Wszystkie trzy warunki muszą zostać spełnione. |
| `WARN` | Pozostałe wyniki, które nie spełniają warunków `ACCEPT` ani `REJECT`. |
| `REJECT` | Pewność < 90%, różnica < 70 punktów procentowych **lub** entropia > 0,50. Wystarczy jeden z tych warunków. |

Ocena opisuje wiarygodność predykcji według [reguł v7](modul_weryfikacji/v7/reguly_weryfikacji_v7.py).

## Przykład do sprawdzenia

1. Otwórz [zdjęcie STOP](docs/scene-demo/02-B-20.jpg) i kliknij „Rozpoznaj znaki”.
2. Sprawdź B-20 z YOLO v3 i włącz „Mapa Grad-CAM”.
3. Wczytaj [zdjęcie D-42](docs/scene-demo/07-D-42.jpg) i sprawdź wynik awaryjny z YOLO v1.

## Pliki

- `app.py` — interfejs wyboru, porównania i edycji zdjęć.
- `image_processing.py` — przekształcenia i zapis obrazu z parametrami.
- `classifier_adapter.py` — przygotowanie obrazów i wspólny interfejs klasyfikatora.
- `modul_CNN/` — modele, trening i ocena klasyfikacji.
- `modul_weryfikacji/` — reguły i wyniki oceny wiarygodności predykcji.
- [Opis integracji i przykłady do sprawdzenia](docs/classifier-integration.md).

## Testy

Testy edytora i adaptera obejmują przekształcenia obrazu, zapis PNG i JSON,
odtwarzanie ustawień oraz przygotowanie danych wejściowych klasyfikatora.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Reguły weryfikacji CNN v7 można sprawdzić osobno:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s modul_weryfikacji/v7 -p test_reguly_weryfikacji_v7.py -v
```
