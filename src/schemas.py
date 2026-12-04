from typing import Literal
from pydantic import BaseModel, Field


class ShipmentInput(BaseModel):
    warehouse_block: Literal["A", "B", "C", "D", "F"] = Field(..., description="Bloco do armazém")
    mode_of_shipment: Literal["Ship", "Flight", "Road"] = Field(..., description="Modal de envio")
    customer_care_calls: int = Field(..., ge=0, le=20, description="Chamados de suporte")
    customer_rating: int = Field(..., ge=1, le=5, description="Avaliação do cliente (1 a 5)")
    cost_of_the_product: float = Field(..., gt=0, description="Valor do produto em USD")
    prior_purchases: int = Field(..., ge=0, le=50, description="Compras anteriores do cliente")
    product_importance: Literal["low", "medium", "high"] = Field(..., description="Importância do produto")
    gender: Literal["M", "F"] = Field(..., description="Gênero do cliente")
    discount_offered: float = Field(..., ge=0, le=100, description="Desconto aplicado")
    weight_in_gms: float = Field(..., gt=0, description="Peso do pacote em gramas")


class PredictionOutput(BaseModel):
    delayed: int
    status_label: str
    delay_probability: float
    recommended_action: str
