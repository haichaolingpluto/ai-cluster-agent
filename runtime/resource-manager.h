#pragma once
#include <jsoncpp/json/json.h>
#include <algorithm>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

struct HostDemand { uint64_t cpu=0,ram=0; };
struct Reservation { std::map<std::string,HostDemand> hosts; std::vector<std::string> gpus;uint64_t vram=0; };

class ResourceManager {
 public:
  struct Host { uint64_t cpu,ram,usedCpu=0,usedRam=0,peakCpu=0,peakRam=0; };
  struct Gpu { std::string node;uint64_t memory,usedVram=0,peakVram=0; bool reserved=false; };
  explicit ResourceManager(const Json::Value& config) {
    for(const auto& n:config["nodes"]) hosts.emplace(n["id"].asString(),Host{n["cpu_cores"].asUInt64(),n["ram_bytes"].asUInt64()});
    for(const auto& g:config["gpus"]) gpus.emplace(g["id"].asString(),Gpu{g["node"].asString(),g["memory_bytes"].asUInt64()});
  }
  std::map<std::string,Host> hosts;
  std::map<std::string,Gpu> gpus;
  bool Reserve(size_t owner,const Reservation& request,std::string& reason) {
    if(allocations.count(owner)) throw std::runtime_error("duplicate resource reservation");
    // Check all demands first. Failure must leave every resource unchanged.
    for(const auto& id:request.gpus) {
      const auto& g=gpus.at(id);
      if(g.reserved){reason="gpu_busy:"+id;return false;}
      if(request.vram>g.memory){reason="vram:"+id;return false;}
    }
    for(const auto& entry:request.hosts) {
      const auto& h=hosts.at(entry.first);
      if(entry.second.cpu>h.cpu-h.usedCpu){reason="cpu:"+entry.first;return false;}
      if(entry.second.ram>h.ram-h.usedRam){reason="ram:"+entry.first;return false;}
    }
    for(const auto& entry:request.hosts) {
      auto& h=hosts.at(entry.first);h.usedCpu+=entry.second.cpu;h.usedRam+=entry.second.ram;
      h.peakCpu=std::max(h.peakCpu,h.usedCpu);h.peakRam=std::max(h.peakRam,h.usedRam);
    }
    for(const auto& id:request.gpus) {
      auto& g=gpus.at(id);g.reserved=true;g.usedVram=request.vram;g.peakVram=std::max(g.peakVram,g.usedVram);
    }
    allocations.emplace(owner,request);Check();return true;
  }
  void Release(size_t owner) {
    auto found=allocations.find(owner);
    if(found==allocations.end())throw std::runtime_error("resource release without reservation");
    for(const auto& entry:found->second.hosts) {
      auto& h=hosts.at(entry.first);
      if(h.usedCpu<entry.second.cpu || h.usedRam<entry.second.ram)throw std::runtime_error("resource underflow");
      h.usedCpu-=entry.second.cpu;h.usedRam-=entry.second.ram;
    }
    for(const auto& id:found->second.gpus){auto& g=gpus.at(id);g.reserved=false;g.usedVram=0;}
    allocations.erase(found);Check();
  }
  bool Owns(size_t owner,const std::string& gpu) const {
    auto allocation=allocations.find(owner);
    return allocation!=allocations.end() && std::find(allocation->second.gpus.begin(),allocation->second.gpus.end(),gpu)!=allocation->second.gpus.end();
  }
  bool Empty() const { return allocations.empty(); }
  Json::Value Snapshot() const {
    Json::Value value;
    for(const auto& entry:hosts) {
      const auto& h=entry.second;Json::Value n;
      n["cpu_capacity"]=Json::UInt64(h.cpu);n["cpu_used"]=Json::UInt64(h.usedCpu);n["cpu_peak"]=Json::UInt64(h.peakCpu);
      n["ram_capacity_bytes"]=Json::UInt64(h.ram);n["ram_used_bytes"]=Json::UInt64(h.usedRam);n["ram_peak_bytes"]=Json::UInt64(h.peakRam);
      value["nodes"][entry.first]=n;
    }
    for(const auto& entry:gpus) {
      const auto& g=entry.second;Json::Value n;n["reserved"]=g.reserved;n["vram_capacity_bytes"]=Json::UInt64(g.memory);
      n["vram_used_bytes"]=Json::UInt64(g.usedVram);n["vram_peak_bytes"]=Json::UInt64(g.peakVram);value["gpus"][entry.first]=n;
    }
    value["active_reservations"]=Json::UInt64(allocations.size());return value;
  }
 private:
  std::map<size_t,Reservation> allocations;
  void Check() const {
    for(const auto& e:hosts)if(e.second.usedCpu>e.second.cpu || e.second.usedRam>e.second.ram)throw std::runtime_error("host capacity invariant failed");
    for(const auto& e:gpus)if(e.second.usedVram>e.second.memory || (!e.second.reserved && e.second.usedVram))throw std::runtime_error("GPU capacity invariant failed");
  }
};
