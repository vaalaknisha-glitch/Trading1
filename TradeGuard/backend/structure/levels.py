"""Incremental pivot clusters. Bounds merge transitively; singleton zones stay hidden."""
from backend.market.models import Candle
from .models import Zone, Swing, StructureConfig


def tolerance(price: float, atr: float | None, atr_factor: float, percent: float) -> float:
    return max((atr or 0)*atr_factor,abs(price)*percent/100,1e-12)


class ZoneBook:
    def __init__(self, config: StructureConfig):
        self.config=config
        self.zones: list[Zone]=[]
        self._touching: set[str]=set()

    def add(self, swing: Swing, atr: float | None):
        radius=tolerance(swing.price,atr,self.config.zone_atr,self.config.zone_percent)/2
        zone=Zone(id=swing.id,lower_bound=swing.price-radius,upper_bound=swing.price+radius,
                  center=swing.price,touches=1,first_seen=swing.confirmation_timestamp,
                  last_seen=swing.confirmation_timestamp,role='RESISTANCE' if swing.side=='HIGH' else 'SUPPORT',strength=1)
        remaining=list(self.zones)
        # Expanding a merged interval can overlap another interval: repeat to fixed point.
        while True:
            matches=[z for z in remaining if z.lower_bound<=zone.upper_bound and z.upper_bound>=zone.lower_bound]
            if not matches:break
            for old in matches:
                remaining.remove(old)
                count=old.touches+zone.touches
                zone=Zone(id=min(old.id,zone.id),lower_bound=min(old.lower_bound,zone.lower_bound),
                          upper_bound=max(old.upper_bound,zone.upper_bound),center=(old.center*old.touches+zone.center*zone.touches)/count,
                          touches=count,reactions=old.reactions+zone.reactions,
                          first_seen=min(old.first_seen,zone.first_seen),last_seen=max(old.last_seen,zone.last_seen),
                          role=old.role if old.role==zone.role else 'MIXED',strength=count+old.reactions+zone.reactions,
                          broken=old.broken or zone.broken,role_flips=old.role_flips+zone.role_flips)
        self.zones=sorted(remaining+[zone],key=lambda z:z.last_seen)[-self.config.max_zones:]
        self._touching.intersection_update(z.id for z in self.zones)

    def update(self, c: Candle, previous: Candle | None):
        updated=[]
        for z in self.zones:
            touches=c.low<=z.upper_bound and c.high>=z.lower_bound
            reaction=touches and z.id not in self._touching and (c.close>z.upper_bound or c.close<z.lower_bound)
            role=z.role;flip=False
            if previous is not None:
                if previous.close<=z.upper_bound and c.close>z.upper_bound and role=='RESISTANCE':role='SUPPORT';flip=True
                elif previous.close>=z.lower_bound and c.close<z.lower_bound and role=='SUPPORT':role='RESISTANCE';flip=True
            updated.append(z.model_copy(update={'role':role,'role_flips':z.role_flips+int(flip),
                           'broken':z.broken or flip,'reactions':z.reactions+int(reaction),
                           'strength':z.touches+z.reactions+int(reaction)}))
            if touches:self._touching.add(z.id)
            else:self._touching.discard(z.id)
        self.zones=updated

    def visible(self):
        return tuple(z for z in self.zones if z.touches>=self.config.zone_min_touches)
