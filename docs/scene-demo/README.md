# Próba pełnej sceny

Kliknij „Wczytaj zdjęcie”, wybierz plik i kliknij „Rozpoznaj znaki”.

W wydaniu 1.0.0 zdjęcia 02-B-20 i 03-D-1 dały B-20 i D-1 z YOLO v3.
Na zdjęciu 06-C-12 awaryjny YOLO v1 dał A-7 i D-6, pominął C-12.
Na [07-D-42.jpg](07-D-42.jpg) v1 odzyskał D-42 po trzech pustych próbach v3.
Każdy z tych wyników otrzymał ACCEPT. To próba funkcjonalna na czterech zdjęciach.

## Wcześniejsza wersja aplikacji

| Zdjęcie | Wynik próby z zapisanymi wagami YOLO v1 i CNN v3 |
| --- | --- |
| [Rondo w Strzegomiu](06-C-12.jpg) | W widoku „Całość” widać pięć ramek. Kliknij miniaturę „C-12”, aby zobaczyć wycinek ze znakiem i włączyć „Mapa Grad-CAM”. |
| [Droga przy Przedwojowie](02-B-20.jpg) | Jedna ramka, CNN wskazał A-21, a weryfikator zwrócił REJECT. |
| [Zdjęcie ze znakiem D-1](03-D-1.jpg) | Detektor pominął znak. Aplikacja wyświetliła komunikat o braku wykryć. |

To przykłady działania interfejsu. Trafność 97,84% w zakładce statystyk dotyczy klasyfikacji gotowych wycinków PTSD. Skuteczność wykrywania na pełnych scenach wymaga osobnego pomiaru.

## Zrzuty z uruchomionej aplikacji

| Zbliżenie znaku STOP i wynik CNN | Całe zdjęcie ronda z ramkami YOLO |
| --- | --- |
| [![Klasa B-20 i ocena ACCEPT obok zdjęcia znaku STOP](recognitionsystem-pojedynczy.png)](recognitionsystem-pojedynczy.png) | [![Pięć ramek na zdjęciu ronda i miniatury pod zdjęciem](recognitionsystem-scena.png)](recognitionsystem-scena.png) |

| Mapa Grad-CAM na wycinku C-12 | Statystyki i najczęściej mylone klasy |
| --- | --- |
| [![Mapa na wybranym wycinku znaku C-12 wraz ze skalą natężenia](recognitionsystem-gradcam.png)](recognitionsystem-gradcam.png) | [![Zakładka Statystyki z wynikami klasyfikacji i macierzą dla najczęściej mylonych klas](recognitionsystem-statystyki.png)](recognitionsystem-statystyki.png) |

## Zdjęcia źródłowe

Fotografie przedstawiono w zmniejszonej wersji. Zbliżenie znaku STOP pochodzi ze zdjęcia drogi przy Przedwojowie (Aw58, CC BY 4.0). Zdjęcie ronda z ramkami i wycinek C-12 z mapą Grad-CAM pochodzą z fotografii ronda w Strzegomiu (Aw58, CC BY-SA 4.0). Opracowania fotografii są dostępne na warunkach odpowiednich licencji.

- Aw58, [Strzegom, DK5, znaki drogowe przed rondem Błogosławionego Księdza Jerzego Popiełuszki - 2023.09 .12.jpg](https://commons.wikimedia.org/wiki/File:Strzegom,_DK5,_znaki_drogowe_przed_rondem_B%C5%82ogos%C5%82awionego_Ksi%C4%99dza_Jerzego_Popie%C5%82uszki_-_2023.09_.12.jpg). [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0).

- Aw58, [Znak B - 20 (stop) przy DK 5 (w głębi wjazd do Przedwojowa) - 2025.08.27.jpg](https://commons.wikimedia.org/wiki/File:Znak_B_-_20_%28stop%29_przy_DK_5_%28w_g%C5%82%C4%99bi_wjazd_do_Przedwojowa%29_-_2025.08.27.jpg). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0).

- Aw58, [Znak drogowy D-1 (2023.07.02.).jpg](https://commons.wikimedia.org/wiki/File:Znak_drogowy_D-1_%282023.07.02.%29.jpg). [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0).

- Grzegorz W. Tężycki, [Okrzeja ~23szvgbv.jpg](https://commons.wikimedia.org/wiki/File:Okrzeja_~23szvgbv.jpg), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0). Zmniejszona wersja [07-D-42.jpg](07-D-42.jpg).

## Wcześniejsze etapy projektu

Zrzuty w katalogu nadrzędnym dokumentują [prototyp podglądu](../image-preview.png), [obsługę błędu odczytu](../image-read-error.png), [pierwszą wersję edytora](../image-editor-preview.png) i [sprawdzenie importu OpenCV](../opencv-import.png).
