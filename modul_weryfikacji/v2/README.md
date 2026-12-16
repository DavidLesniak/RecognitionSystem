# Weryfikacja predykcji CNN V2 – wersja archiwalna

[Spis wersji modułu](../README.md) · [Aktualna wersja V3](../v3/README.md)

V2 stanowi wcześniejszy etap rozwoju modułu weryfikacji predykcji znaków drogowych. W tej wersji opracowano pierwsze reguły oceny wiarygodności odpowiedzi CNN, przeanalizowano wpływ progów decyzyjnych na wyniki oraz przygotowano narzędzia do analizy pomyłek i ręcznej kontroli etykiet.

## Model i reguły weryfikacji

Model `traffic_classifier_v2.keras` przyjmuje zdjęcia RGB o wymiarach 64 × 64 piksele i rozpoznaje 92 klasy znaków drogowych.

Moduł wykorzystuje confidence (najwyższy wynik Softmax), margin (różnicę między dwoma najwyższymi wynikami) oraz entropy (entropię rozkładu wyników Softmax).

| Decyzja | Warunki V2 |
| --- | --- |
| `ACCEPT` | confidence ≥ 0,99 **i** margin ≥ 0,99 **i** entropy ≤ 0,05 |
| `REJECT` | confidence < 0,90 **lub** margin < 0,70 **lub** entropy > 0,50 |
| `WARN` | Pozostałe przypadki |

Decyzja `ACCEPT` oznacza spełnienie progów akceptacji, a nie gwarancję poprawności klasyfikacji.

## Wyniki historycznych analiz

Poniższe wartości pochodzą z wcześniejszych eksperymentów V2 i zapisanych wyników. Nie są wynikami ponownego uruchomienia modelu na aktualnym zbiorze danych.

| Analiza | Wynik |
| --- | ---: |
| Losowa próbka testowa (`seed=13`) | 98 / 100 zgodnych z etykietami |
| Pełny zbiór testowy | 4172 / 4298 zgodnych z etykietami (97,07%) |
| Niezgodności z etykietami na pełnym teście | 126 |
| Zbiór walidacyjny | 3349 zdjęć |
| Decyzje ACCEPT na walidacji | 3273 |
| Decyzje WARN na walidacji | 48 |
| Decyzje REJECT na walidacji | 28 |
| Pokrycie ACCEPT na walidacji | 97,73% |

Wyniki można przeglądać w dołączonych plikach [wyniki_predykcji.csv](wyniki_predykcji.csv), [wyniki_calego_testu.csv](wyniki_calego_testu.csv), [wyniki_walidacji.csv](wyniki_walidacji.csv) i [decyzje_walidacji.csv](decyzje_walidacji.csv).

Zgodność z etykietami oznacza porównanie wyniku CNN z przypisaną etykietą zdjęcia. Nie stanowi niezależnej ręcznej oceny poprawności każdego rozpoznania.

## Zawartość modułu V2

| Skrypt | Przeznaczenie |
| --- | --- |
| `pierwsza_predykcja.py` | Predykcja pojedynczego zdjęcia i obliczenie miar. |
| `analiza_predykcji.py` | Analiza losowej próbki do 100 zdjęć testowych. |
| `podsumowanie_predykcji.py` | Podsumowanie miar dla predykcji zgodnych i niezgodnych z etykietami. |
| `analiza_calego_testu.py` | Obliczenie predykcji dla pełnego zbioru testowego. |
| `analiza_walidacji.py` | Analiza podzbioru walidacyjnego wydzielonego z danych treningowych. |
| `analiza_progow.py` | Porównanie wpływu progów na pokrycie i liczbę zaakceptowanych niezgodności. |
| `reguly_weryfikacji.py` | Implementacja reguł ACCEPT, WARN i REJECT. |
| `test_reguly_weryfikacji.py` | Pięć testów jednostkowych reguł decyzyjnych. |
| `modul_decyzyjny.py` | Zastosowanie reguł do zapisanych wyników walidacji. |
| `analiza_bledow.py` | Wyszukiwanie predykcji niezgodnych z etykietami. |
| `podglad_bledow.py` | Przygotowanie planszy z przykładami pomyłek. |
| `weryfikacja_etykiet.py` | Przygotowanie tabeli do ręcznej kontroli etykiet. |

Do analizy pomyłek przygotowano również [planszę z przykładami](podglad_bledow.jpg) i [tabelę do ręcznej weryfikacji etykiet](weryfikacja_etykiet.csv). Rozbieżność pomiędzy predykcją a etykietą wskazuje przypadek wymagający sprawdzenia; nie oznacza automatycznie błędnej etykiety.

## Status wersji i ograniczenia

Kod oraz wyniki V2 zachowano w celach archiwalnych. Skrypty wykonujące predykcje wymagają oryginalnego zbioru PTSD z 92 klasami, zgodnymi nazwami i kolejnością klas modelu V2 oraz historycznym podziałem danych.

Obecne archiwum `PTSD_znaki.zip` zawiera 94 klasy, więc nie jest bezpośrednio zgodne z modelem V2. Samo rozpakowanie archiwum lub zmiana ścieżek w skryptach nie wystarczy do poprawnego odtworzenia historycznych eksperymentów. Nie należy zmieniać etykiet ani usuwać klas z aktualnego zbioru w celu dopasowania go do V2.

Skrypty analizujące zapisane pliki CSV oraz testy samych reguł nie wymagają ponownego wykonywania predykcji z obrazów. Część skryptów zapisuje wyniki, dlatego ponowne ich uruchomienie może zastąpić istniejące pliki CSV.

Aktualną wersją modułu jest V3. Pełna instrukcja uruchomienia, testowania i odtwarzania wyników znajduje się w [README V3](../v3/README.md).
