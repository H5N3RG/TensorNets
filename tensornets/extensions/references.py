"""SDK v2 declarative reference contracts and narrowly scoped native services.

References are canonical immutable artifact identities, not arbitrary objects,
paths or token arrays. Neither discovery nor graph preflight imports plugins.
"""
import copy

REF_TYPES={"RawDataset","PreparedDataset","Tokenizer","WorkerPool"}
# Explicitly supported native service contracts; no arbitrary operation dispatch.
SERVICES={"prepare_dataset":"tns-prepare-data",
          "raw_dataset_library":"tns-dataset",
          "prepared_dataset_library":"tns-prepared-dataset"}
FORKABLE={op:service for service,op in SERVICES.items()}

def contract(service):
    import nodetorch_ops
    if service not in SERVICES:raise ValueError("Unsupported native SDK service")
    c=nodetorch_ops.CORE[SERVICES[service]]
    if service=="raw_dataset_library":return {**c,"params":{k:c["params"][k] for k in ("ref","allow_partial")}}
    return c

def validate_planner(spec,planner):
    if not isinstance(planner,dict):raise ValueError("SDK v2 requires a declarative planner")
    native_outputs={k:t for k,t in spec["outputs"].items() if t in REF_TYPES}
    outputs=planner.get("outputs")
    if not isinstance(outputs,dict) or set(outputs)!=set(native_outputs):
        raise ValueError("Each native reference output requires an exact planner mapping")
    if planner.get("kind")=="passthrough":
        if set(planner)!={"kind","outputs"}:raise ValueError("Invalid passthrough planner")
        for port,source in outputs.items():
            if not isinstance(source,str) or spec["inputs"].get(source)!=native_outputs[port] or source in spec["optional_inputs"]:
                raise ValueError("Passthrough references must map a required input of the same type")
    elif planner.get("kind")=="service":
        if set(planner)!={"kind","service","inputs","parameters","outputs"}:raise ValueError("Invalid service planner")
        c=contract(planner["service"])
        inputs,params=planner["inputs"],planner["parameters"]
        if not isinstance(inputs,dict) or set(inputs)-set(c["inputs"]) or set(c["inputs"])-set(c.get("optional_inputs",[]))-set(inputs):
            raise ValueError("Native service input mapping is incomplete")
        for port,source in inputs.items():
            if not isinstance(source,str) or spec["inputs"].get(source)!=c["inputs"][port]:
                raise ValueError("Native service input type mismatch")
            if port not in c.get("optional_inputs",[]) and source in spec["optional_inputs"]:
                raise ValueError("Required native service input cannot map an optional port")
        if not isinstance(params,dict) or set(params)!=set(c["params"]):
            raise ValueError("Map each native service parameter to a package parameter or literal")
        for mapping in params.values():
            if not isinstance(mapping,dict) or set(mapping) not in ({"parameter"},{"value"}):
                raise ValueError("Parameter mapping requires parameter or value")
            if "parameter" in mapping and (not isinstance(mapping["parameter"],str) or mapping["parameter"] not in spec["parameters"]):
                raise ValueError("Unknown mapped custom parameter")
        for port,source in outputs.items():
            if not isinstance(source,str) or c["outputs"].get(source)!=native_outputs[port]:
                raise ValueError("Native service output type mismatch")
        if not outputs:raise ValueError("Native service planner must return at least one verified reference")
    else:raise ValueError("Unsupported declarative planner kind")
    return copy.deepcopy(planner)

def validate_reference(typ,value,*,planned=False):
    import graph_data_jobs as data
    from tensornets.network import worker_pool
    if not isinstance(value,dict):raise ValueError("Expected "+typ+" reference")
    if typ=="WorkerPool":
        if set(value)!={"workers"} or worker_pool.validate_names(value["workers"])!=value["workers"]:
            raise ValueError("Invalid WorkerPool reference")
        return value
    if value.get("type")!=typ:raise ValueError("Expected "+typ+" reference")
    if value.get("pending") is True:
        if not planned:raise ValueError(typ+" has not materialized")
        # Only real native planners may produce a pending reference; an old
        # recipe marker is not a typed prepared artifact.
        expected=("ref","allow_partial","producer") if typ=="RawDataset" else ("recipe","producer","preparation_id","preparation_sha256","tokenizer_hash")
        if not all(k in value for k in expected):raise ValueError("Incomplete planned "+typ+" reference")
        return value
    if typ=="RawDataset":data.inspect_raw(value)
    elif typ=="PreparedDataset":data.inspect_prepared(value)
    elif typ=="Tokenizer":data.inspect_prepared({**value,"type":"PreparedDataset"})
    return value

def service_inputs(planner,inputs):
    result={port:inputs[source] for port,source in planner["inputs"].items() if source in inputs}
    c=contract(planner["service"])
    if set(c["inputs"])-set(c.get("optional_inputs",[]))-set(result):
        raise ValueError("Native service requires connected inputs")
    return result

def service_parameters(planner,params):
    return {port:copy.deepcopy(params[m["parameter"]] if "parameter" in m else m["value"]) for port,m in planner["parameters"].items()}

def plan_service(service,key,inputs,params):
    import graph_data_jobs as data
    if service=="prepare_dataset":
        return data.plan_prepare_request(key,inputs,params)
    if service=="raw_dataset_library":
        return data.plan_library_request(key,params)
    if service=="prepared_dataset_library":
        return data.plan_prepared_library_request(key,params)
    raise ValueError("Unsupported native SDK service")

def run_service(service,ex,key,inputs,plan):
    import graph_data_jobs as data
    if service=="prepare_dataset":return data.run_prepare_request(ex,key,inputs,plan)
    if service=="raw_dataset_library":return data.run_library_request(plan)
    if service=="prepared_dataset_library":return data.run_prepared_library_request(plan)
    raise ValueError("Unsupported native SDK service")

def origin(nodes,links,binding):
    """Trace only certified same-reference passthroughs through editable nodes."""
    import nodetorch_ops
    seen=set()
    while binding is not None:
        key,port=binding
        if binding in seen:raise ValueError("Reference lineage cycle")
        seen.add(binding)
        planner=nodetorch_ops.CORE[nodes[key]["operation"]].get("custom_planner") or {}
        if planner.get("kind")!="passthrough" or port not in planner.get("outputs",{}):return binding
        binding=links[key].get(planner["outputs"][port])
    raise ValueError("Reference passthrough is missing its input")
