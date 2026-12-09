"""Contract and clause storage (SQLAlchemy: PostgreSQL in production, SQLite locally)."""
import uuid
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker


class Base(DeclarativeBase):
    pass


class Contract(Base):
    __tablename__ = "contracts"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    name: Mapped[str] = mapped_column(String(255))
    filename: Mapped[str] = mapped_column(String(255))
    pages: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    clauses: Mapped[list["Clause"]] = relationship(back_populates="contract", order_by="Clause.idx",
                                                   cascade="all, delete-orphan")


class Clause(Base):
    __tablename__ = "clauses"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)  # "<contract_id>:<idx>"
    contract_id: Mapped[str] = mapped_column(ForeignKey("contracts.id"), index=True)
    idx: Mapped[int] = mapped_column(Integer)
    section: Mapped[str] = mapped_column(String(64))
    heading: Mapped[str] = mapped_column(String(255))
    text: Mapped[str] = mapped_column(Text)
    page: Mapped[int] = mapped_column(Integer)
    start: Mapped[int] = mapped_column(Integer)  # char offsets into Contract.text
    end: Mapped[int] = mapped_column(Integer)
    contract: Mapped[Contract] = relationship(back_populates="clauses")


class Store:
    def __init__(self, url: str):
        if url.startswith("sqlite:///"):
            Path(url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(url, future=True)
        Base.metadata.create_all(self.engine)
        self._session = sessionmaker(self.engine, expire_on_commit=False)

    def session(self) -> Session:
        return self._session()

    def add_contract(self, contract: Contract) -> Contract:
        with self.session() as s, s.begin():
            s.add(contract)
        return contract

    def list_contracts(self) -> list[Contract]:
        with self.session() as s:
            return list(s.scalars(select(Contract).order_by(Contract.created_at)))

    def get_contract(self, contract_id: str) -> Contract | None:
        with self.session() as s:
            return s.get(Contract, contract_id)

    def clauses(self, contract_id: str | None = None) -> list[Clause]:
        with self.session() as s:
            query = select(Clause).order_by(Clause.contract_id, Clause.idx)
            if contract_id:
                query = query.where(Clause.contract_id == contract_id)
            return list(s.scalars(query))

    def clause_count(self, contract_id: str) -> int:
        return len(self.clauses(contract_id))
