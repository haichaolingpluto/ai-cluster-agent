#include "runtime/resource-manager.h"
#include <iostream>
void require(bool condition,const std::string& what){if(!condition)throw std::runtime_error(what);}
int main(){
 Json::Value c;
 for(auto id:{"n0","n1"}){Json::Value n;n["id"]=id;n["cpu_cores"]=2;n["ram_bytes"]=100;c["nodes"].append(n);}
 for(unsigned i=0;i<2;i++){Json::Value g;g["id"]="g"+std::to_string(i);g["node"]="n"+std::to_string(i);g["memory_bytes"]=100;c["gpus"].append(g);}
 ResourceManager manager(c);std::string reason;Reservation first;first.gpus={"g0"};first.vram=50;first.hosts["n0"]={1,20};
 require(manager.Reserve(1,first,reason),"first allocation");require(manager.Owns(1,"g0") && !manager.Owns(2,"g0"),"lease ownership isolation");
 Reservation gang;gang.gpus={"g0","g1"};gang.vram=50;gang.hosts["n0"]={1,20};gang.hosts["n1"]={1,20};
 auto before=manager.Snapshot();require(!manager.Reserve(2,gang,reason),"occupied gang must wait");
 require(before==manager.Snapshot(),"failed gang must not allocate a subset");require(!manager.gpus.at("g1").reserved,"free GPU leaked into failed gang");
 manager.Release(1);require(!manager.Owns(1,"g0"),"ownership removed on release");require(manager.Reserve(2,gang,reason),"gang starts after release");manager.Release(2);require(manager.Empty(),"gang resources released");
 bool rejected=false;try{manager.Release(2);}catch(const std::runtime_error&){rejected=true;}require(rejected,"double release rejected");
 Reservation memory;memory.hosts["n0"]={1,80};require(manager.Reserve(3,memory,reason),"memory reservation");
 Reservation conflicting;conflicting.hosts["n0"]={1,30};before=manager.Snapshot();require(!manager.Reserve(4,conflicting,reason),"RAM oversubscription rejected");
 require(reason=="ram:n0" && before==manager.Snapshot(),"RAM failure does not mutate state");manager.Release(3);
 conflicting.hosts["n0"]={3,0};require(!manager.Reserve(5,conflicting,reason) && reason=="cpu:n0","CPU oversubscription rejected");
 Reservation tooLarge;tooLarge.gpus={"g1"};tooLarge.vram=101;require(!manager.Reserve(6,tooLarge,reason) && reason=="vram:g1","VRAM limit checked");
 require(manager.Empty(),"final resource ledger empty");std::cout<<"Atomic gang, host memory, CPU, VRAM and double release checks passed.\n";
}
