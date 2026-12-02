#pragma once
#include "common.h"
#include <unordered_set>
#include <unordered_map>
#include <limits>
#include <vector>
#include <algorithm>
#include <tuple>

struct AgentTimeNode {
    int agent_id = -1;
    int time_step = 0;
    bool operator==(const AgentTimeNode& other) const noexcept
    {
        return agent_id == other.agent_id && time_step == other.time_step;
    }
    bool operator < (const AgentTimeNode& other) const noexcept
    {
        return std::tie(agent_id, time_step) < std::tie(other.agent_id, other.time_step);
    }
};

// LNSW: time-indexed vertex key used by the penalty table
struct TimeStepKey
{
    int location = -1;
    int timestep = 0;
    bool operator==(const TimeStepKey& other) const noexcept
    {
        return location == other.location && timestep == other.timestep;
    }
};

// LNSW: directed edge key (u -> v at timestep t)
struct EdgeKey
{
    int from = -1;
    int to = -1;
    int timestep = 0;
    EdgeKey(int from = -1, int to = -1, int timestep = 0) :
            from(std::min(from, to)), to(std::max(from, to)), timestep(timestep) {}
    bool operator==(const EdgeKey& other) const noexcept
    {
        return from == other.from && to == other.to && timestep == other.timestep;
    }
};

struct GoalKey
{
    int location = -1;
    bool operator==(const GoalKey& other) const noexcept
    {
        return location == other.location;
    }
};

// LNSW: helper hash functors for the unordered penalty maps
struct TimeStepKeyHasher
{
    size_t operator()(const TimeStepKey& key) const noexcept
    {
        size_t seed = 0;
        seed ^= std::hash<int>()(key.location) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
        seed ^= std::hash<int>()(key.timestep) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
        return seed;
    }
};

struct EdgeKeyHasher
{
    size_t operator()(const EdgeKey& key) const noexcept
    {
        size_t seed = 0;
        seed ^= std::hash<int>()(key.from) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
        seed ^= std::hash<int>()(key.to) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
        seed ^= std::hash<int>()(key.timestep) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
        return seed;
    }
};

struct GoalKeyHasher
{
    size_t operator()(const GoalKey& key) const noexcept
    {
        size_t seed = std::hash<int>()(key.location);
        //seed ^= std::hash<int>()(key.location) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
        //seed ^= std::hash<int>()(key.agent) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
        return seed;
    }
};

struct AgentTimeNodeHasher
{
    size_t operator()(const AgentTimeNode& n) const noexcept
    {
        size_t seed = 0;
        seed ^= std::hash<int>()(n.agent_id) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
        seed ^= std::hash<int>()(n.time_step) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
        return seed;
    }
};

using AgentTimeNodes = std::unordered_set<AgentTimeNode, AgentTimeNodeHasher>;

// LNSW: stores the accumulated penalty and the agents occupying the resource
struct WeightEntry
{
    double penalty = 0;
    std::unordered_set<int> agents;
};

struct WeightGoalEntry
{
    double penalty = 0;
    int goal_time = -1;
    AgentTimeNodes agent_times;
};

struct WeightConflict
{
    enum class Type { Vertex, Edge, Goal } type = Type::Vertex;
    TimeStepKey vertex;
    EdgeKey edge;
    GoalKey goal;
};

// LNSW: central table that maintains penalties for vertices and edges
class WeightTable
{
public:
    explicit WeightTable(double base_penalty = 1.0) : base_penalty(base_penalty) {}

    void reset();
    void insertPath(int agent_id, const Path& path);
    void erasePath(int agent_id, const Path& path);

    double getVertexPenalty(int loc, int timestep) const;
    double getEdgePenalty(int from, int to, int timestep) const;
    double getGoalPenalty(int loc, int timestep) const;
    double getGoalPassPenalty(int loc, int timestep) const;

    void addPenalty(const TimeStepKey& key, double delta);
    void addPenalty(const EdgeKey& key, double delta);
    void addPenalty(const GoalKey& key, double delta);
    void reducePenalties(double factor, double goal_penalty_threshold = -1);
    void scaleCosts(double factor);
    void setBasePenalty(double value);

    std::vector<int> getVertexAgents(int loc, int timestep) const;
    std::vector<int> getEdgeAgents(int from, int to, int timestep) const;
    std::vector<int> getGoalAgents(int loc, int timestep) const;

    
    void calcGoalAgent(int loc, int goal_time, AgentTimeNodes& agent_times) const;
    int calcGoalAgentCount(int loc, int goal_time) const;

    double getBasePenalty() const { return base_penalty; }

    unordered_map<TimeStepKey, WeightEntry, TimeStepKeyHasher> vertex_table;
    unordered_map<EdgeKey, WeightEntry, EdgeKeyHasher> edge_table;
    unordered_map<GoalKey, WeightGoalEntry, GoalKeyHasher> goal_table;
    unordered_map<int, std::unordered_set<int>> location_time_index;
    unordered_map<GoalKey, bool, GoalKeyHasher> hard_goal_markers;

    unordered_map<TimeStepKey, WeightConflict, TimeStepKeyHasher> vertex_conflicts;
    unordered_map<EdgeKey, WeightConflict, EdgeKeyHasher> edge_conflicts;
    unordered_map<GoalKey, WeightConflict, GoalKeyHasher> goal_conflicts;

    double conflict_penalty = 0;

private:
    double base_penalty;
    
    void insertVertex(int agent_id, int loc, int timestep);
    void insertEdge(int agent_id, int from, int to, int timestep);
    void insertGoal(int agent_id, int loc, int time);
    void eraseVertex(int agent_id, int loc, int timestep);
    void eraseEdge(int agent_id, int from, int to, int timestep);
    void eraseGoal(int agent_id, int loc, int time);
    void recomputeConflictPenalty();
};
