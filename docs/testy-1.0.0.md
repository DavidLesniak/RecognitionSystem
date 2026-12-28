# RecognitionSystem 1.0.0 – kontrola integracji na CPU

28.12.2026 · Windows 11 x64 · wariant `empty` · YOLO v3, awaryjnie v1, CNN v7, weryfikator v7

## Powtórzenie pomiaru na obrazach z eksperymentu

Uruchomiono kod aplikacji z rzeczywistymi wagami, odczytując ponownie wszystkie zdjęcia.
Przed obliczeniami porównano sumy SHA-256 z adnotacjami. Zestaw to te same 600 zdjęć
ze znakiem i 100 skorygowanych negatywów z wcześniejszego eksperymentu. Wynik służy
kontroli integracji. Niezależna ocena na nowych trasach pozostaje osobnym zadaniem.

| Miara | Wynik |
| --- | ---: |
| Główny znak z dopasowaniem IoU ≥ 0,50 | 538/600 (89,67%) |
| Dopasowanie i właściwa klasa CNN | 511/600 (85,17%) |
| Główne znaki odzyskane dzięki v1 | 17 |
| Zdjęcia wymagające uruchomienia v1 | 141/700 |
| Zdjęcia bez znaku z co najmniej jedną ramką | 6/100 |
| Zdjęcia bez znaku z dowolnym wynikiem po uwzględnieniu zbliżeń | 7/100 |
| Zdjęcia bez znaku z co najmniej jednym ACCEPT łącznie ze zbliżeniami | 3/100 |

Dla oznaczonego celu wybrano ramkę o największym IoU. Zgodność klasy liczono przy
IoU ≥ 0,50 niezależnie od decyzji weryfikatora. Negatywy z ramką liczono raz na zdjęcie
przed awaryjną klasyfikacją całego kadru. Na Z04_41 mechanizm zbliżeń zwrócił A-7
z ACCEPT bez detekcji. ACCEPT oznacza spełnienie progów CNN i nie gwarantuje obecności znaku.

Liczby ramek na każdym zdjęciu zgadzają się z wcześniejszym zapisem GPU.
Na 19 zdjęciach współrzędne różniły się o maksymalnie 5 pikseli.
Przykłady z `sample.json` dały te same ramki, klasy i decyzje – D-4a z v3, D-42
z v1 po dwóch ocenach CNN oraz brak detekcji. Dla D-42 zwykły wycinek miał 115 × 55 px,
a poszerzony 133 × 63 px. Oba otrzymały ACCEPT.

## Identyfikatory danych

- Adnotacje `evalreview/annotations.json` – SHA-256 `f60771b8213bcda1734ff5b805138f93d9a1e713fec154dd6fa5c730f2afef43`.
- YOLO v3 – `a22a274589171e32307953cf5ec2c45cb9960877cd751409f179f5ed747474a1`.
- YOLO v1 – `10b8fe4d8b759bbb2acdb2fc1d4c7b9ae7557a59d0a827e73f14c293dc260d82`.
- CNN v7 po odtworzeniu – `d3f11c94b39890d3da7ae0c3ea354ec4d0711e4385f99e4a5eed31ff59f785fa`.

## Próba interfejsu

Pomyślnie wykonano 41 testów aplikacji i 9 testów reguł weryfikacji.
W demonstracji zdjęcia dały B-20, D-1, A-7 i D-6 na rondzie oraz D-42.
Pominięto C-12.
[Procedura kontroli paczki](../windows/README.md).
