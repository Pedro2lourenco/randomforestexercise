Aqui está um README.md breve, estruturado e direto ao ponto para o seu código.

---

# Classificação Binária com Random Forest e Ajuste de Limiar

Este projeto implementa um pipeline completo de aprendizado de máquina para classificação binária utilizando a biblioteca scikit-learn. O objetivo principal é treinar um modelo de Random Forest, avaliar seu desempenho por meio de diferentes métricas e otimizar o limiar (threshold) de decisão para maximizar o F1-Score.

## Funcionalidades do Código

* **Geração de Dados:** Criação de um conjunto de dados sintético para classificação binária.
* **Treinamento:** Ajuste de um modelo Random Forest Classifier.
* **Avaliação de Desempenho:**
* Cálculo e plotagem da curva ROC-AUC.
* Matriz de confusão estilizada com Seaborn.
* Relatório de classificação (Precision, Recall e F1-Score).


* **Otimização de Limiar:** Varredura iterativa de limiares de probabilidade (de 0.1 a 0.95) para encontrar o ponto ideal que maximiza o F1-Score.

---

## Requisitos

As seguintes bibliotecas Python são necessárias para executar o código:

```bash
pip install numpy pandas scikit-learn matplotlib seaborn

```

---

## Estrutura do Pipeline

1. **Pré-processamento:** Divisão dos dados em conjuntos de treino (67%) e teste (33%).
2. **Modelagem:** Treinamento do `RandomForestClassifier` com parâmetros padrão.
3. **Predição:** Extração tanto das classes preditas quanto das probabilidades associadas à classe positiva.
4. **Visualização:** Exibição dos gráficos de desempenho (Curva ROC e Matriz de Confusão).
5. **Otimização:** Loop de busca pelo melhor limiar de decisão com base na métrica F1-Score.

---

## Resultados Esperados

O script exibirá no console:

* As dimensões das matrizes de treino e teste.
* A pontuação da área sob a curva ROC (AUC Score).
* O relatório de classificação para os limiares de teste (0.3, 0.5 e 0.7).
* O valor do limiar otimizado e o respectivo F1-Score máximo atingido.

Duas janelas gráficas serão abertas consecutivamente mostrando a Curva ROC e a Matriz de Confusão.