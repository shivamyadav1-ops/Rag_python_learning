# main.py
from fastapi import FastAPI, HTTPException,status
from pydantic import BaseModel, Field

app = FastAPI()

# --- Models ---
class ItemCreate(BaseModel):
    name: str
    price: float = Field(gt=0, description="Must be positive")
    tags: list[str] = []


class ItemResponse(BaseModel):
    id: int
    name: str
    price: float
    tags: list[str]


class ItemUpdate(BaseModel):
    name: str | None = None
    price: float | None = Field(default=None, gt=0)
    tags: list[str] | None = None

# --- Fake DB ---
db: dict[int, dict] = {}
next_id = 1

# --- Routes ---
@app.get("/items", response_model=list[ItemResponse])
def list_items(skip: int = 0, limit: int = 10):
    items = list(db.values())
    return items[skip : skip + limit]

@app.post("/items", response_model=ItemResponse, status_code=status.HTTP_201_CREATED)
def create_item(item: ItemCreate):
    global next_id
    new_item = {"id": next_id, **item.model_dump()}
    db[next_id] = new_item
    next_id += 1
    return new_item

@app.get("/items/{item_id}", response_model=ItemResponse)
def get_item(item_id: int):
    if item_id not in db:
        raise HTTPException(status_code=404, detail=f"Item {item_id} not found")
    return db[item_id]

@app.delete("/items/{item_id}", status_code=204)
def delete_item(item_id: int):
    
    if item_id not in db:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Item not found"
        )
    del db[item_id]


@app.put('/items/{item_id}')
def update(item_id:int,body:ItemCreate):
    if item_id not in db:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Item not found"
        )

    db[item_id].update(body.model_dump())
    return db[item_id]


@app.patch("/items/{item_id}", response_model=ItemResponse)
def partial_update(item_id: int, body: ItemUpdate):

    if item_id not in db:
        raise HTTPException(
            status_code=404,
            detail=f"Item {item_id} not found"
        )

    update_data = body.model_dump(
        exclude_unset=True,
        exclude_none=True
    )

    db[item_id].update(update_data)

    return db[item_id]