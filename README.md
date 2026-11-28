# RecognitionSystem

RecognitionSystem to projekt inżynierski dotyczący klasyfikacji polskich znaków
drogowych i oceny wiarygodności predykcji. Aplikacja pozwala edytować zdjęcie
znaku i sprawdzić, jak model klasyfikuje aktualny obraz.

## Uruchomienie na Windows

Wymagania: Python 3.12 i Git. Poniższe polecenia są przeznaczone dla PowerShell na Windows.

```powershell
git clone https://github.com/DavidLesniak/RecognitionSystem.git
cd RecognitionSystem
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

## Rozpoznawanie znaków na całym zdjęciu

Wybierz tryb **Całe zdjęcie**, kliknij **Wczytaj zdjęcie**, a następnie **Wykryj znaki**.
YOLO v1 zaznacza ramki na scenie. CNN v3 i moduł weryfikacji oceniają osobno każdy
wycinek z oryginalnej rozdzielczości. Kliknij ramkę lub miniaturę, aby obejrzeć
wycinek, nazwę znaku i miary CNN. Pewność detekcji YOLO jest podana osobno pod
przyciskami. Przełącznik **Grad-CAM** zaznacza na czerwono obszary wspierające
wybraną klasę. **Filtry wycinka** otwierają osobne okno edycji wybranego wycinka. Po zmianie filtrów
kliknij **Klasyfikuj zdjęcie**. Zmiana zaznaczenia otwiera oryginalny wycinek.

Zakładka **Statystyki** pokazuje wyniki CNN v3 na 4298 oznaczonych wycinkach PTSD
bez filtrów. Każdy wiersz macierzy odpowiada prawdziwej klasie, a kolumna klasie
przewidzianej. Puste komórki mają wartość zero.

[Zdjęcia do demonstracji, zrzuty aplikacji i źródła](docs/scene-demo/README.md)

## Edycja zdjęć

W trybie „Pojedynczy znak” przycisk „Wczytaj zdjęcie” otwiera plik i pokazuje jego nazwę oraz wymiary.
Po lewej stronie widać podgląd zdjęcia, a po prawej decyzję modelu i panel „Filtry”.

Ustaw jasność, kontrast, nasycenie, gamma, wyostrzanie, odszumianie lub
lokalną poprawę kontrastu (CLAHE). Podgląd odświeża się automatycznie po krótkiej
przerwie w zmianie ustawień. Gamma poniżej 1 rozjaśnia zdjęcie.
„Przywróć oryginał” resetuje filtry. Każde przeliczenie zaczyna się od oryginału.

„Zapisz wynik” zapisuje obraz PNG w pełnej rozdzielczości i plik JSON o tej samej
nazwie. JSON zawiera ustawienia filtrów, identyfikator źródła i wersje bibliotek,
co ułatwia odtworzenie edycji. Zapis jest dostępny po przeliczeniu podglądu.

## Klasyfikacja i weryfikacja

Wczytaj zdjęcie znaku i kliknij „Klasyfikuj zdjęcie”. Panel „Decyzja modelu”
pokazuje kod i nazwę znaku, ocenę wiarygodności oraz pewność, margines i entropię
dla obrazu widocznego w podglądzie. Przy `WARN` lub `REJECT` aplikacja
pokazuje też drugi najbardziej prawdopodobny znak i jego wynik. Po zmianie
zdjęcia lub filtrów kliknij przycisk ponownie, aby obliczyć nowe wyniki.

Aplikacja używa zapisanego modelu CNN v3 `znaki` z 94 klasami. Przed predykcją
adapter przygotowuje dla modelu obraz RGB o rozmiarze 128 × 128 pikseli.
Nazwy znaków są odczytywane z [pliku etykiet](modul_CNN/model_cnn_gotowy/v3/znaki/etykiety_znaki.csv).

Weryfikator modelu v3 `znaki` bierze pod uwagę pewność modelu, różnicę między
dwoma najwyższymi prawdopodobieństwami oraz entropię, która rośnie, gdy model
rozkłada prawdopodobieństwo na więcej klas.

| Ocena | Kiedy się pojawia |
| --- | --- |
| `ACCEPT` | Pewność ≥ 97%, różnica ≥ 95 punktów procentowych **i** entropia ≤ 0,12. Wszystkie trzy warunki muszą zostać spełnione. |
| `WARN` | Pozostałe wyniki, które nie spełniają warunków `ACCEPT` ani `REJECT`. |
| `REJECT` | Pewność < 90%, różnica < 70 punktów procentowych **lub** entropia > 0,50. Wystarczy jeden z tych warunków. |

Ocena opisuje wiarygodność predykcji według [reguł v3](modul_weryfikacji/v3/reguly_weryfikacji_v3.py).

## Przykład do sprawdzenia

1. Rozpakuj `PTSD_znaki.zip` i otwórz w aplikacji zdjęcie
   `PTSD_znaki/test/A-1/2019_0719_142601_003 0157_0.jpg`.
2. Kliknij „Klasyfikuj zdjęcie”. Ustaw jasność na `+15` i ponów klasyfikację
   po odświeżeniu podglądu.
3. W przeprowadzonej próbie obie wersje zdjęcia dały wynik `A-1` i ocenę `ACCEPT`.

Przykład z oceną `REJECT` i pełniejsze wyniki prób są w [opisie integracji](docs/classifier-integration.md#sprawdzenie-aplikacji-na-zapisanym-modelu).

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

Reguły weryfikacji CNN v3 można sprawdzić osobno:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s modul_weryfikacji/v3 -p test_reguly_weryfikacji_v3.py -v
```
