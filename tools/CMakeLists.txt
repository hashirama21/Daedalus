add_executable(daedalus-inspect inspect.cpp)
target_link_libraries(daedalus-inspect PRIVATE daedalus::daedalus)
install(TARGETS daedalus-inspect RUNTIME DESTINATION bin)
