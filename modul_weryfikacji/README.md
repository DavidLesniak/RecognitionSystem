# Moduł weryfikacji predykcji CNN

[README całego projektu](../README.md)

Moduł weryfikacji jest częścią projektu RecognitionSystem. Jego zadaniem jest ocena wiarygodności predykcji modelu CNN klasyfikującego polskie znaki drogowe. Na podstawie wyników modelu określa, czy predykcję można zaakceptować automatycznie, czy wymaga ona ręcznego sprawdzenia.

## Zasada działania

Moduł wykorzystuje trzy miary obliczane z rozkładu wyników Softmax:

- **Confidence** – najwyższa wartość Softmax, odpowiadająca przewidzianej klasie.
- **Margin** – różnica między dwoma najwyższymi wynikami Softmax.
- **Entropy** – entropia rozkładu wyników, opisująca ich rozproszenie między klasami.

Na podstawie ustalonych progów moduł zwraca jedną z trzech decyzji:

| Decyzja | Znaczenie |
| --- | --- |
| `ACCEPT` | Predykcja spełnia wszystkie progi akceptacji. |
| `WARN` | Wynik wymaga sprawdzenia. |
| `REJECT` | Predykcja zostaje odrzucona jako niewystarczająco wiarygodna. |

Decyzja `ACCEPT` nie gwarantuje poprawności rozpoznania. Podczas analiz na oznaczonych danych zgodność przewidzianej klasy z etykietą zdjęcia sprawdzana jest oddzielnie.

## Wersje modułu

| Wersja | Model CNN | Zakres prac |
| --- | --- | --- |
| [V2 – wersja archiwalna](v2/readme.md) | 92 klasy, RGB 64 × 64 | Pierwsze analizy predykcji, dobór progów, reguły decyzyjne, analiza błędów i przygotowanie danych do ręcznej kontroli etykiet. |
| [V3 – aktualna wersja](v3/README.md) | 94 klasy, RGB 128 × 128 | Dostosowanie weryfikatora do nowego modelu i zbioru danych, dobór progów, testy zbiorowe, analiza kalibracji oraz demonstracje z Grad-CAM. |

V2 dokumentuje wcześniejszy etap rozwoju modułu. V3 jest aktualną wersją wykorzystywaną w głównej aplikacji projektu. Szczegółowe reguły i wyniki pomiarów znajdują się w dokumentacji poszczególnych wersji.

## Uruchomienie i testowanie

Aby uruchomić aktualny moduł, przejdź do **[instrukcji V3](v3/README.md)**. Opisano w niej przygotowanie środowiska, modelu i danych, testy reguł, predykcję pojedynczego zdjęcia, demonstracje oraz odtworzenie analiz walidacyjnych i testowych.

Instrukcja uruchomienia całej aplikacji znajduje się w [głównym README projektu](../README.md).
