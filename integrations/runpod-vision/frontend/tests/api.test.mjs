import test from 'node:test';
import assert from 'node:assert/strict';
import {paisa, normalizedUrl, post, request, local} from '../src/api.ts';

test('prices convert exactly to integer paisa and reject fractional paisa',()=>{
 assert.equal(paisa('450.25'),45025);assert.equal(paisa('0.01'),1);assert.equal(paisa('320.1'),32010);
 for(const input of ['-1','0.001','1e5','NaN','', '999999999999999999'])assert.throws(()=>paisa(input));
});
test('connection normalization preserves gateway paths and excludes credentials',()=>{
 globalThis.location={protocol:'http:'};assert.equal(normalizedUrl('http://localhost:8080/commerce/api/v1/'),'http://localhost:8080/commerce');
 assert.throws(()=>normalizedUrl('https://user:secret@example.com'));assert.throws(()=>normalizedUrl('https://example.com?token=secret'));
 globalThis.location={protocol:'https:'};assert.throws(()=>normalizedUrl('http://localhost:8080'));
});
test('checkout sends scope and the caller idempotency reference unchanged',async()=>{
 let captured;globalThis.fetch=async(url,options)=>{captured={url,options};return Response.json({id:'order-1'});};
 const body={cart:{TEA:2},reference:'retry-same-reference'};
 assert.equal((await post(local,'commerce','/orders',body)).id,'order-1');
 assert.equal(captured.url,'http://localhost:8080/commerce/api/v1/orders');
 assert.equal(captured.options.headers['X-Organization-Id'],'my-business');assert.deepEqual(JSON.parse(captured.options.body),body);
});
test('upload and FastAPI validation details reach the user',async()=>{
 globalThis.fetch=async()=>Response.json({error:{message:'Validation failed',details:{errors:['Missing required columns: sku']}}},{status:400});
 await assert.rejects(()=>request(local,'forecasting','/data/upload/sales'),/Missing required columns: sku/);
 globalThis.fetch=async()=>Response.json({error:{message:'Request payload failed validation',details:{errors:[{loc:['body','quantity'],msg:'Must be positive'}]}}},{status:422});
 await assert.rejects(()=>request(local,'commerce','/orders'),/body.quantity: Must be positive/);
 globalThis.fetch=async()=>Response.json({detail:[{loc:['body','quantity'],msg:'Must be positive'}]},{status:422});
 await assert.rejects(()=>request(local,'commerce','/orders'),/quantity: Must be positive/);
});
