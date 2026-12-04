# Previsão de Atraso em Entregas de E-Commerce (End-to-End Machine Learning)

Aplicação completa (**end-to-end**) de Machine Learning Supervisionado para Classificação, desenvolvida com base na arquitetura estudada em aula (`ml_fastapi_for_churn`). O projeto transforma um modelo preditivo em uma API RESTful com **FastAPI** e uma **interface web operacional** para apoio à tomada de decisão logística.

---

## Arquitetura e Fluxo End-to-End

```text
Dataset (Kaggle: E-Commerce Shipping Data)
   └──► Preparação dos Dados (src/prepare_data.py)
           └──► Treinamento e Avaliação (src/train.py)
                   └──► Modelo Serializado (models/delivery_model.joblib)
                           └──► API RESTful FastAPI (app/main.py)
                                   └──► Aplicação Web Operacional (app/static/index.html)
```

---

## Respostas às Questões da Proposta

### 1. Qual dataset foi escolhido e qual problema ele representa?
* **Dataset:** *E-Commerce Shipping Data* (disponível no Kaggle — `prachi13/customer-analytics`), contendo registros históricos de envios de uma empresa internacional de comércio eletrônico.
* **Problema representado:** Atrasos na entrega de pedidos impactam diretamente a satisfação do cliente, geram custos extras com suporte e aumentam o cancelamento de compras futuras. O problema consiste em prever, no momento do despacho do pedido, se a encomenda chegará no prazo ou sofrerá atraso.

### 2. Qual é a variável-alvo (target) que será prevista?
* A variável-alvo é **`Reached.on.Time_Y.N`** (renomeada no pipeline como `delayed`), que indica o status final da entrega do pedido.

### 3. Quais são as classes possíveis?
O problema é modelado como **Classificação Binária**:
* **`0` — Entrega no Prazo (Baixo Risco):** O pedido tem alta probabilidade de ser entregue dentro da janela prevista.
* **`1` — Risco de Atraso (Alto Risco):** O pedido apresenta características associadas a atraso logístico e requer atenção preventiva.

### 4. Quais informações serão utilizadas como entrada do modelo?
O modelo recebe 10 variáveis operacionais e comerciais do pedido:
* `warehouse_block`: Bloco do centro de distribuição (`A`, `B`, `C`, `D`, `F`).
* `mode_of_shipment`: Modal de transporte (`Flight`, `Ship`, `Road`).
* `customer_care_calls`: Número de ligações do cliente ao suporte para rastrear/consultar o pedido.
* `customer_rating`: Avaliação histórica do cliente (`1` a `5`).
* `cost_of_the_product`: Valor do produto (em USD).
* `prior_purchases`: Quantidade de compras anteriores feitas pelo cliente.
* `product_importance`: Nível de prioridade do produto (`low`, `medium`, `high`).
* `gender`: Gênero do comprador (`M` ou `F`).
* `discount_offered`: Percentual/valor de desconto aplicado no pedido.
* `weight_in_gms`: Peso líquido do pacote em gramas.

### 5. Quem utilizaria essa aplicação e com qual finalidade?
* **Público-alvo:** Analistas de logística, coordenadores de expedição e equipes de atendimento ao cliente (SAC) de e-commerces.
* **Finalidade:** Identificar pedidos críticos antes que o atraso aconteça, permitindo ações preventivas como priorização na fila de despacho, troca de modal de transporte ou comunicação proativa com o cliente.

### 6. O que a aplicação fará com a classificação produzida pelo modelo?
A partir da resposta do endpoint `/predict` da API:
* **Se a classe for `0` (No Prazo):** O sistema libera o pedido para o fluxo padrão de expedição.
* **Se a classe for `1` (Risco de Atraso):** O sistema sinaliza o pedido como **Alerta Logístico**, exibe a probabilidade estimada de atraso e recomenda automaticamente uma ação operacional (ex.: *priorizar triagem no centro de distribuição ou revisar modal de envio*).

### 7. Como seria a interface ou experiência de uso dessa solução?
A solução conta com um **Painel Web de Triagem Logística** servido diretamente pela aplicação:
1. O operador preenche os dados de um pedido (ou seleciona cenários pré-configurados de teste com um clique).
2. Ao clicar em **"Analisar Risco de Entrega"**, o front-end envia uma requisição `POST` em JSON para a API FastAPI (`/predict`).
3. A interface exibe imediatamente o diagnóstico visual (**Verde: Entrega no Prazo** ou **Vermelho: Risco de Atraso**), a porcentagem de confiança/risco e a recomendação prática para a equipe.

---

## Como Executar o Projeto Localmente

### 1. Instalar as dependências
```bash
pip install -r requirements.txt
```

### 2. Gerar/preparar o dataset e treinar o modelo
```bash
python src/prepare_data.py
python src/train.py
```

### 3. Iniciar a API e a Aplicação Web
```bash
uvicorn app.main:app --reload
```

### 4. Acessar no navegador
* **Aplicação Web (Interface do Usuário):** http://127.0.0.1:8000/
* **Documentação Interativa da API (Swagger):** http://127.0.0.1:8000/docs
