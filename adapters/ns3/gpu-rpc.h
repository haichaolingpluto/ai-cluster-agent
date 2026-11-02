#pragma once
#include <jsoncpp/json/json.h>
#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

// Control RPC uses host sockets; simulated payload uses ns-3 sockets below.
class Rpc {
 public:
  explicit Rpc(uint16_t port) {
    fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) throw std::runtime_error("control socket failed");
    timeval tv{60, 0}; setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    int one=1; setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    sockaddr_in addr{}; addr.sin_family=AF_INET; addr.sin_port=htons(port);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr),sizeof(addr))<0)
      throw std::runtime_error("control connection failed");
    Json::Value hello = Read();
    if (hello["version"].asInt()!=2 || !hello["reference_event_step"].asBool())
      throw std::runtime_error("reference protocol v2 required");
  }
  ~Rpc() { if(fd>=0) ::close(fd); }
  std::vector<Json::Value> Call(const Json::Value& value, const std::string& terminal) {
    Json::StreamWriterBuilder writer; writer["indentation"]="";
    std::string line=Json::writeString(writer,value)+"\n";
    size_t offset=0;
    while(offset<line.size()) {
      ssize_t n=::send(fd,line.data()+offset,line.size()-offset,MSG_NOSIGNAL);
      if(n<=0) throw std::runtime_error("control send failed");
      offset+=n;
    }
    std::vector<Json::Value> events;
    for(size_t i=0;i<1024;i++) {
      Json::Value event=Read(); events.push_back(event);
      if(event["event"].asString()==terminal) return events;
    }
    throw std::runtime_error("missing terminal response");
  }
 private:
  int fd=-1;
  std::string buffer;
  Json::Value Read() {
    while(buffer.find('\n')==std::string::npos) {
      char chunk[4096]; ssize_t n=::recv(fd,chunk,sizeof(chunk),0);
      if(n==0) throw std::runtime_error("GPU daemon disconnected");
      if(n<0) throw std::runtime_error("control receive error/timeout");
      buffer.append(chunk,n);
      if(buffer.size()>1048576) throw std::runtime_error("control message too large");
    }
    size_t end=buffer.find('\n'); std::string line=buffer.substr(0,end);buffer.erase(0,end+1);
    Json::Value value; Json::CharReaderBuilder reader; std::string error;
    std::unique_ptr<Json::CharReader> parser(reader.newCharReader());
    if(!parser->parse(line.data(),line.data()+line.size(),&value,&error)) throw std::runtime_error(error);
    if(value["event"].asString()=="error") throw std::runtime_error(value["message"].asString());
    return value;
  }
};

