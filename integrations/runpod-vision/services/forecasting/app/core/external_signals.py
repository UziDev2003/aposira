"""Fixed-source public data ingestion with bounded requests and provenance.

No arbitrary URLs, JavaScript execution, sales synthesis, or silent parser fallback.
"""
from datetime import date, datetime, timedelta, timezone
import json
import math
import re
from urllib.robotparser import RobotFileParser
import httpx
import pandas as pd
from app.models import ExternalSnapshot

PBS_URL='https://www.pbs.gov.pk/price-statistics/'
WEATHER_URL='https://archive-api.open-meteo.com/v1/archive'
USER_AGENT='APOSIRA-Research/2.0'

def _get(url, params=None):
    # Redirects are deliberately not followed to another origin.
    with httpx.Client(timeout=httpx.Timeout(30.,connect=10.),follow_redirects=False,headers={'User-Agent':USER_AGENT}) as client:
        with client.stream('GET',url,params=params) as response:
            response.raise_for_status()
            chunks=[];size=0
            for chunk in response.iter_bytes():
                size+=len(chunk)
                if size>3_000_000:raise ValueError('External source response exceeds the 3 MB limit')
                chunks.append(chunk)
    return b''.join(chunks).decode('utf-8')

def parse_pbs_spi(markup, today=None):
    today=today or date.today()
    # Parse literal arrays from the published chart. Never evaluate page scripts.
    start=markup.find('function drawSPIChart')
    if start<0:raise ValueError('PBS chart structure changed; no values were imported')
    section=markup[start:start+25000]
    categories=re.search(r'categories\s*:\s*\[([^\]]+)\]',section,re.S)
    series=re.search(r'''name\s*:\s*['"]Combined['"]\s*,\s*data\s*:\s*\[([^\]]+)\]''',section,re.S)
    if not categories or not series:raise ValueError('PBS Combined SPI series was not found')
    dates=re.findall(r'''['"](\d{2}-\d{2}-\d{4})['"]''',categories.group(1))
    values=json.loads('['+series.group(1).strip()+']')
    if len(dates)!=len(values) or len(dates)<2:raise ValueError('PBS chart date and value counts do not match')
    rows=[]
    for day,value in zip(dates,values):
        day=datetime.strptime(day,'%d-%m-%Y').date()
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or abs(value)>100 or day>today:
            raise ValueError('PBS series contains an invalid date or percentage')
        rows.append({'date':day.isoformat(),'spi_change_wow_pct':float(value)})
    if len({r['date'] for r in rows})!=len(rows):raise ValueError('PBS series has duplicate dates')
    return sorted(rows,key=lambda row:row['date'])

def fetch_pbs():
    robots=RobotFileParser();robots.parse(_get('https://www.pbs.gov.pk/robots.txt').splitlines())
    if not robots.can_fetch(USER_AGENT,PBS_URL):raise ValueError('PBS robots policy does not allow this page')
    rows=parse_pbs_spi(_get(PBS_URL))
    return {'source_url':PBS_URL,'attribution':'Pakistan Bureau of Statistics','metric':'Combined SPI week over week percentage change',
            'usage':'Market context only; no assumed release dates or synthetic SKU sales','rows':rows}

def fetch_weather(latitude,longitude,start,end):
    if start<date(2020,1,1) or end>date.today()-timedelta(days=7) or start>end or (end-start).days>2192:
        raise ValueError('Weather dates must span at most six years from 2020 and end at least seven days before today')
    data=json.loads(_get(WEATHER_URL,{'latitude':latitude,'longitude':longitude,'start_date':start.isoformat(),'end_date':end.isoformat(),
        'daily':'temperature_2m_mean,precipitation_sum','timezone':'Asia/Karachi'}))
    daily=data.get('daily',{});times=daily.get('time',[]);temps=daily.get('temperature_2m_mean',[]);rain=daily.get('precipitation_sum',[])
    if not times or not len(times)==len(temps)==len(rain):raise ValueError('Weather response has incomplete daily arrays')
    rows=[]
    for day,temp,precip in zip(times,temps,rain):
        if temp is None or precip is None:continue
        if not math.isfinite(float(temp)) or not -90<=temp<=65 or not math.isfinite(float(precip)) or not 0<=precip<=2000:
            raise ValueError('Weather source returned invalid observations')
        if not start<=date.fromisoformat(day)<=end:raise ValueError('Weather response dates do not match the requested range')
        rows.append({'date':day,'temperature_2m_mean':float(temp),'precipitation_sum':float(precip)})
    if not rows:raise ValueError('No valid weather observations returned')
    if len({r['date'] for r in rows})!=len(rows):raise ValueError('Weather source returned duplicate dates')
    rows.sort(key=lambda r:r['date'])
    return {'source_url':WEATHER_URL,'attribution':'Weather data by Open-Meteo.com, CC BY 4.0',
        'terms_url':'https://open-meteo.com/en/terms','license_url':'https://creativecommons.org/licenses/by/4.0/',
        'usage':'Free endpoint for noncommercial evaluation; commercial use requires appropriate provider access',
        'latitude':latitude,'longitude':longitude,'start_date':start.isoformat(),'end_date':end.isoformat(),'rows':rows}

def save_snapshot(session,source,store_id,payload):
    row=session.get(ExternalSnapshot,(source,store_id))
    if row is None:
        row=ExternalSnapshot(source=source,store_id=store_id);session.add(row)
    row.fetched_at=datetime.now(timezone.utc);row.payload_json=json.dumps(payload,allow_nan=False)
    session.flush()
    return row

def summary(row):
    payload=json.loads(row.payload_json);rows=payload.pop('rows',[])
    return {'source':row.source,'store_id':row.store_id,'fetched_at':row.fetched_at.replace(tzinfo=timezone.utc).isoformat(),**payload,
        'count':len(rows),'first_date':rows[0]['date'] if rows else None,'last_date':rows[-1]['date'] if rows else None,'latest':rows[-1] if rows else None}

def weather_for_store(session,store_id):
    row=session.get(ExternalSnapshot,('open_meteo_weather',store_id))
    if row is None:return None
    frame=pd.DataFrame(json.loads(row.payload_json)['rows']);frame['date']=pd.to_datetime(frame.date)
    return frame
