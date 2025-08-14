
# Implementing RabbitMQ Queue for rnd_calculate Endpoint

Based on my analysis of the codebase, I can see that RabbitMQ is already implemented for the `generate_project_summary` endpoint, but not for the `rnd_calculate` endpoint. Here's how we can implement the same queue system for the `rnd_calculate` endpoint:

## 1. Modify the `rnd_calculate` endpoint in app.py

Change the `rnd_calculate` endpoint to use the RabbitMQ publisher instead of background tasks:

```python
@app.post("/rnd_calculate")
async def rnd_calculate(data: RndCalculateData, request: Request, background_task: BackgroundTasks):
    try:
        request_id = str(uuid.uuid1())
        debug_log(f"request started with id: {request_id}", "rnd_calculate", request_id)
        debug_log(f"data in /rnd_calculate: {str(data)}", "rnd_calculate", request_id)
        projectId = data.projectId
        companyId = data.companyId
        if projectId is None or companyId is None:
            debug_log(f"Need both projectId and companyId", "rnd_calculate", request_id)
            return JSONResponse(content={"status": f"Need projectId or a companyId"}, status_code=401)

        debug_log(f"starting rnd_calculate thread for project:{projectId} and company:{companyId}","rnd_calculate",request_id)

        # Create a message for RabbitMQ
        message = {
            "request_id": request_id,
            "projectId": projectId,
            "companyId": companyId,
            "service": "rnd_calculate"  # Add service type to distinguish from other messages
        }

        # Create an entry in the database for tracking
        create_entry_for_queue_request(companyId=companyId, request_id=request_id, projectId=projectId)

        # Publish the message to RabbitMQ
        await publisher.publish(
            queue=QUEUE_NAME,
            message=json.dumps(message)
        )

        return JSONResponse(content={"status": f"process started with id: {str(request_id)}"}, status_code=200)
    except Exception as e:
        error_log(400,f"exception occurred in rnd_calculate: {str(e)}","rnd_calculate",request_id)
        return JSONResponse(content={"status": f"process started with id: {str(request_id)}"}, status_code=500)
```

## 2. Update the RabbitMQ consumer in tasks.py

Modify the `handle_msg` function in tasks.py to handle the `rnd_calculate` service:

```python
@broker.subscriber(queue=task_queue, retry=True)
async def handle_msg(msg: RabbitMessage):
    try:
        data = json.loads(msg.body.decode('utf-8'))
        project_id = data.get("projectId")
        company_id = data.get("companyId")
        request_id = data.get("request_id")
        service = data.get("service", "queue")  # Default to 'queue' for backward compatibility

        querry = f"SELECT * FROM certaintimaster.master_ai_request WHERE projectId = '{project_id}' AND service = '{service}' AND status = 'processing' ORDER BY createdtime DESC"
        with engine.begin() as conn:
            res = conn.execute(text(querry)).fetchall()

        if res:
            message = {
                "request_id": request_id,
                "projectId": project_id,
                "companyId": company_id,
                "service": service
            }
            await broker.publish(
                message=json.dumps(message),
                queue=QUEUE_NAME
            )
            await msg.ack()
        else:
            print(f"Processing message: {json.dumps(data, indent=1)}")

            debug_log(f"updating status field to processing for {request_id} {str(project_id)} of company {str(company_id)} from certaintimaster.master_ai_request","processing_by_worker")
            querry = f"UPDATE certaintimaster.master_ai_request SET status = 'processing' WHERE requestId = '{request_id}' AND service = '{service}'"    
            inti = time.time()
            status, td2 = db.run_query(querry, engine)
            debug_log(f"sql run time taken: {str(time.time()-inti)}","processing_by_worker", request_id)

            # Handle different service types
            if service == "rnd_calculate":
                from src.assessment.assessment import calculate_rnd_potential
                await asyncio.to_thread(calculate_rnd_potential, project_id, company_id, request_id)
            elif project_id and company_id:
                await asyncio.to_thread(ingest_project_information, project_id, company_id, request_id)
            elif company_id:
                await asyncio.to_thread(ingest_company_information, company_id, request_id)
            else:
                print(f"Invalid data for task {request_id}: {data}")

            await msg.ack()

            debug_log(f"updating status field to processed for {request_id} {str(project_id)} of company {str(company_id)} from certaintimaster.master_ai_request","processed_by_worker")
            querry = f"UPDATE certaintimaster.master_ai_request SET status = 'processed' WHERE requestId = '{request_id}' AND service = '{service}'"    
            inti = time.time()
            status, td2 = db.run_query(querry, engine)
            debug_log(f"sql run time taken: {str(time.time()-inti)}","processed_by_worker", request_id)
    except Exception as e:
        req_id_safe = locals().get("request_id", "unknown")
        error_log(400, f"exception occurred: {str(e)}", "consumer-exception", req_id_safe)
        await msg.nack(requeue=True)
```

## 3. Update the create_entry_for_queue_request function

Modify the `create_entry_for_queue_request` function to accept a service parameter:

```python
def create_entry_for_queue_request(request_id, companyId, projectId='all', service='queue'):
    debug_log("adding record in master_ai_request","create_entry_for_queue_request",request_id)
    df = pd.DataFrame({ 
        "id": [str(uuid.uuid1())], 
        "service":[service], 
        "requestId":[request_id], 
        "companyId": [companyId], 
        "projectId": [projectId], 
        "projectCode": [None], 
        "status": ['queued'], 
        "createdby":['system']
    }, columns=["id", "service", "requestId", "companyId", "projectId", "projectCode", "status", "createdby"])
    inti = time.time()
    df.to_sql("master_ai_request", engine, if_exists="append", index=False)
    debug_log(f"sql insert time taken: {str(time.time()-inti)}","create_entry_for_queue_request",request_id)
```

## 4. Update the rnd_calculate call in the app.py file

```python
# In the rnd_calculate function
create_entry_for_queue_request(companyId=companyId, request_id=request_id, projectId=projectId, service="rnd_calculate")
```

## Benefits of This Implementation

1. **Scalability**: The RabbitMQ queue allows for better scaling of the R&D calculation process, as it can be processed by separate worker instances.
2. **Resilience**: If the worker processing the R&D calculation fails, the message can be requeued and processed by another worker.
3. **Load Balancing**: The queue helps distribute the workload across multiple workers, preventing any single worker from being overwhelmed.
4. **Consistency**: Using the same queue system for both project summary generation and R&D calculation provides a consistent architecture.

## Conclusion

By implementing RabbitMQ for the `rnd_calculate` endpoint, we've improved the system's architecture by making it more consistent, scalable, and resilient. The R&D calculation process will now be handled by the same queue system as the project summary generation process, allowing for better resource utilization and error handling.
