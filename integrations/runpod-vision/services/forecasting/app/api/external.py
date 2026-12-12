from datetime import date, datetime, timedelta, timezone
import json
import httpx
from fastapi import APIRouter, Depends, Query, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session
from apocore.database import get_db
from app.models import ExternalSnapshot
from app.schemas import ExternalRefreshRequest
from app.core.external_signals import fetch_weather, fetch_pbs, save_snapshot, summary

router=APIRouter(prefix='/external',tags=['external'])

@router.get('/status',summary='Attributed external signal cache status')
def status(store_id:str=Query(...,min_length=1),db:Session=Depends(get_db)):
    rows=db.execute(select(ExternalSnapshot).where(ExternalSnapshot.store_id.in_([store_id,'PK']))).scalars().all()
    return {'data':[summary(row) for row in rows],'count':len(rows)}

@router.post('/refresh',summary='Refresh Pakistan weather and scrape official SPI context')
def refresh(payload:ExternalRefreshRequest,db:Session=Depends(get_db)):
    warnings=[];results=[]
    sources=[('open_meteo_weather',payload.store_id)]
    if payload.include_prices:sources.append(('pbs_spi','PK'))
    for source,store_id in sources:
        existing=db.get(ExternalSnapshot,(source,store_id))
        cached=json.loads(existing.payload_json) if existing else {}
        recent=existing and (datetime.now(timezone.utc)-existing.fetched_at.replace(tzinfo=timezone.utc))<timedelta(hours=6)
        same=source=='pbs_spi' or (cached.get('latitude')==payload.latitude and cached.get('longitude')==payload.longitude and cached.get('start_date')==payload.start_date.isoformat() and cached.get('end_date')==payload.end_date.isoformat())
        if recent and same:
            results.append({**summary(existing),'cached':True});continue
        try:
            data=fetch_pbs() if source=='pbs_spi' else fetch_weather(payload.latitude,payload.longitude,payload.start_date,payload.end_date)
        except (httpx.HTTPError,ValueError,KeyError,TypeError) as exc:
            warnings.append(f'{source}: source unavailable or validation failed ({str(exc)[:200]}). Prior cache was retained.');continue
        result=save_snapshot(db,source,store_id,data);db.commit()
        results.append({**summary(result),'cached':False})
    if not results:raise HTTPException(status_code=502,detail='; '.join(warnings))
    return {'data':results,'count':len(results),'warnings':warnings}
