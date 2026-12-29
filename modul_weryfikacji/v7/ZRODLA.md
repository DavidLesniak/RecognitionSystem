# Bibliografia i źródła — weryfikacja predykcji CNN V7

## I. Publikacje naukowe

**[1]** Yonatan Geifman, Ran El-Yaniv (2017). [Selective Classification for Deep Neural Networks](https://arxiv.org/abs/1705.08500). arXiv:1705.08500.

**[2]** Chuan Guo, Geoff Pleiss, Yu Sun, Kilian Q. Weinberger (2017). [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html). Proceedings of the 34th International Conference on Machine Learning, PMLR, 70, 1321–1330.

**[3]** Ramprasaath R. Selvaraju, Michael Cogswell, Abhishek Das, Ramakrishna Vedantam, Devi Parikh, Dhruv Batra (2016). [Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization](https://arxiv.org/abs/1610.02391). arXiv:1610.02391.

**[4]** Aditya Chattopadhyay, Anirban Sarkar, Prantik Howlader, Vineeth N Balasubramanian (2017). [Grad-CAM++: Improved Visual Explanations for Deep Convolutional Networks](https://arxiv.org/abs/1710.11063). arXiv:1710.11063.

*Dla publikacji z arXiv podano rok pierwszego udostępnienia preprintu.*

## II. Dokumentacja i przykłady

**[5]** TensorFlow. [tf.keras.models.load_model](https://www.tensorflow.org/api_docs/python/tf/keras/models/load_model). Dokumentacja API.

**[6]** TensorFlow. [Image classification](https://www.tensorflow.org/tutorials/images/classification). Samouczek.

**[7]** Keras. [Image data loading](https://keras.io/api/data_loading/image/). Dokumentacja image_dataset_from_directory.

**[8]** NumPy. [numpy.argsort](https://numpy.org/doc/stable/reference/generated/numpy.argsort.html). Dokumentacja API.

**[9]** modAL. [Uncertainty sampling](https://modal-python.readthedocs.io/en/latest/content/query_strategies/uncertainty_sampling.html). Dokumentacja metod wyboru próbek w uczeniu aktywnym.

**[10]** scikit-learn. [Tuning the decision threshold for class prediction](https://scikit-learn.org/stable/modules/classification_threshold.html). Przewodnik użytkownika.

**[11]** scikit-learn. [recall_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.recall_score.html). Dokumentacja metryki czułości.

**[12]** Python Software Foundation. [unittest — Unit testing framework](https://docs.python.org/3.12/library/unittest.html). Dokumentacja Pythona 3.12.

**[13]** Python Software Foundation. [csv — CSV File Reading and Writing](https://docs.python.org/3.12/library/csv.html). Dokumentacja Pythona 3.12.

**[14]** Chollet, F. [Grad-CAM class activation visualization](https://keras.io/examples/vision/grad_cam/). Keras Code Examples.

**[15]** TensorFlow. [tf.GradientTape](https://www.tensorflow.org/api_docs/python/tf/GradientTape). Dokumentacja API.

*Linki sprawdzono 29.12.2026.*

## III. Źródła według plików

| Plik                                                             | Źródła                                                                                                                                                                                                                                                                                                                                                                                                                  |
| ---------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`pierwsza_predykcja_v7.py`](pierwsza_predykcja_v7.py)           | [1](https://arxiv.org/abs/1705.08500), [5](https://www.tensorflow.org/api_docs/python/tf/keras/models/load_model), [6](https://www.tensorflow.org/tutorials/images/classification), [8](https://numpy.org/doc/stable/reference/generated/numpy.argsort.html), [9](https://modal-python.readthedocs.io/en/latest/content/query_strategies/uncertainty_sampling.html)                                                     |
| [`analiza_walidacji_v7.py`](analiza_walidacji_v7.py)             | [1](https://arxiv.org/abs/1705.08500), [5](https://www.tensorflow.org/api_docs/python/tf/keras/models/load_model), [6](https://www.tensorflow.org/tutorials/images/classification), [7](https://keras.io/api/data_loading/image/), [9](https://modal-python.readthedocs.io/en/latest/content/query_strategies/uncertainty_sampling.html), [13](https://docs.python.org/3.12/library/csv.html)                           |
| [`analiza_progow_v7.py`](analiza_progow_v7.py)                   | [1](https://arxiv.org/abs/1705.08500), [9](https://modal-python.readthedocs.io/en/latest/content/query_strategies/uncertainty_sampling.html), [10](https://scikit-learn.org/stable/modules/classification_threshold.html), [13](https://docs.python.org/3.12/library/csv.html)                                                                                                                                          |
| [`reguly_weryfikacji_v7.py`](reguly_weryfikacji_v7.py)           | [1](https://arxiv.org/abs/1705.08500), [9](https://modal-python.readthedocs.io/en/latest/content/query_strategies/uncertainty_sampling.html), [10](https://scikit-learn.org/stable/modules/classification_threshold.html)                                                                                                                                                                                               |
| [`test_reguly_weryfikacji_v7.py`](test_reguly_weryfikacji_v7.py) | [12](https://docs.python.org/3.12/library/unittest.html)                                                                                                                                                                                                                                                                                                                                                                |
| [`modul_decyzyjny_v7.py`](modul_decyzyjny_v7.py)                 | [1](https://arxiv.org/abs/1705.08500), [13](https://docs.python.org/3.12/library/csv.html)                                                                                                                                                                                                                                                                                                                              |
| [`analiza_testu_v7.py`](analiza_testu_v7.py)                     | [1](https://arxiv.org/abs/1705.08500), [5](https://www.tensorflow.org/api_docs/python/tf/keras/models/load_model), [7](https://keras.io/api/data_loading/image/), [9](https://modal-python.readthedocs.io/en/latest/content/query_strategies/uncertainty_sampling.html), [11](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.recall_score.html), [13](https://docs.python.org/3.12/library/csv.html) |
| [`analiza_kalibracji_v7.py`](analiza_kalibracji_v7.py)           | [2](https://proceedings.mlr.press/v70/guo17a.html), [13](https://docs.python.org/3.12/library/csv.html)                                                                                                                                                                                                                                                                                                                 |
| [`modul_weryfikacji/v3/grad_cam.py`](../v3/grad_cam.py)          | [3](https://arxiv.org/abs/1610.02391), [4](https://arxiv.org/abs/1710.11063), [14](https://keras.io/examples/vision/grad_cam/), [15](https://www.tensorflow.org/api_docs/python/tf/GradientTape)                                                                                                                                                                                                                        |
| [`prediction_assessment.py`](../../prediction_assessment.py)     | [1](https://arxiv.org/abs/1705.08500), [9](https://modal-python.readthedocs.io/en/latest/content/query_strategies/uncertainty_sampling.html)                                                                                                                                                                                                                                                                            |

Progi ACCEPT, WARN i REJECT ustalono w projekcie. Wartości dla V7 sprawdzono na zbiorze walidacyjnym.
