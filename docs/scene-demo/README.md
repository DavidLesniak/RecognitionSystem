# Próba pełnej sceny

Kliknij „Wczytaj”, wybierz zdjęcie i kliknij „Rozpoznaj znaki”.

| Zdjęcie | Wynik próby z zapisanymi wagami YOLO v1 i CNN v3 |
| --- | --- |
| [Rondo w Strzegomiu](06-C-12.jpg) | Pięć ramek. Wybierz miniaturę 3, aby zobaczyć znak C-12 i włączyć Grad-CAM. Wśród pozostałych obiektów są też tablice kierunkowe. |
| [Droga przy Przedwojowie](02-B-20.jpg) | Jedna ramka, CNN wskazał A-21, a weryfikator zwrócił REJECT. |
| [Zdjęcie ze znakiem D-1](03-D-1.jpg) | Detektor pominął znak. Aplikacja wyświetliła komunikat o braku wykryć. |

To przykłady działania interfejsu. Trafność 97,84% w zakładce statystyk dotyczy klasyfikacji gotowych wycinków PTSD. Skuteczność wykrywania na pełnych scenach wymaga osobnego pomiaru.

## Zrzuty z uruchomionej aplikacji

[Pojedynczy znak](recognitionsystem-pojedynczy.png) · [Analiza sceny](recognitionsystem-scena.png) · [Grad-CAM](recognitionsystem-gradcam.png) · [Macierz pomyłek](recognitionsystem-statystyki.png)

## Zdjęcia źródłowe

Fotografie przedstawiono w zmniejszonej wersji. Zrzut trybu pojedynczego znaku zawiera kadr znaku STOP ze zdjęcia drogi przy Przedwojowie (Aw58, CC BY 4.0). Zrzuty analizy i Grad-CAM zawierają fotografię ronda z zaznaczeniami aplikacji. Fotografia i jej opracowania są dostępne na warunkach podanej licencji.

- Aw58, [Strzegom, DK5, znaki drogowe przed rondem Błogosławionego Księdza Jerzego Popiełuszki - 2023.09 .12.jpg](https://commons.wikimedia.org/wiki/File:Strzegom,_DK5,_znaki_drogowe_przed_rondem_B%C5%82ogos%C5%82awionego_Ksi%C4%99dza_Jerzego_Popie%C5%82uszki_-_2023.09_.12.jpg). [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0).

- Aw58, [Znak B - 20 (stop) przy DK 5 (w głębi wjazd do Przedwojowa) - 2025.08.27.jpg](https://commons.wikimedia.org/wiki/File:Znak_B_-_20_%28stop%29_przy_DK_5_%28w_g%C5%82%C4%99bi_wjazd_do_Przedwojowa%29_-_2025.08.27.jpg). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0).

- Aw58, [Znak drogowy D-1 (2023.07.02.).jpg](https://commons.wikimedia.org/wiki/File:Znak_drogowy_D-1_%282023.07.02.%29.jpg). [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0).
